"""Tier-1b per-speaker voice-pack polishing against a frozen W8A8 RuneVox v8 base checkpoint."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from research.runevox_v8.enroll_voice_v8 import (
    ENROLL_EQ_KNOTS,
    ENROLL_FILM_LOG_BOUND,
    ENROLL_HEAD_EQ_BOUND,
    eval_speaker_controls,
)
from research.runevox_v8.export_v8 import export_voice_staging
from research.runevox_v8.losses44k import (
    CRITIC_WEIGHTS_44K,
    CrispnessLoss44k,
    Discriminators44k,
    HighBandEnvelopeLoss44k,
    MultiResSpectralLoss44k,
    QuietRegionLoss44k,
    YINAlignedHarmonicCurvatureLoss44k,
    log_rms_envelope_loss_44k,
)
from research.runevox_v8.model_v8 import RuneVoxV8Base, VoiceControls
from research.runevox_v8.qat_v8 import apply_w8_ptq_folded_v8_inplace, strip_qat_wrappers_sd
from research.runevox_v8.source44k import HOP_LENGTH_44K, N_BINS_44K, SAMPLE_RATE_44K
from research.runevox_v8.train_planner_v8 import MultiSpeakerCorpusV8, compute_planner_losses
from research.runevox_v8.train_unified_v8 import (
    build_full_utterance_acoustic_batch,
    compute_voiced_hnr_and_quiet_gain_loss,
    forward_full_utterance_and_head_crop,
)
from research.vocos_v4.losses import (
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    sample_pair_aug,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def polish_seen_speaker(
    model: RuneVoxV8Base,
    ck: dict,
    base_sha256: str,
    corpus: MultiSpeakerCorpusV8,
    speaker: str,
    dev: torch.device,
    staging_root: Path,
    packs_root: Path,
    pack_bin: Path,
    steps_t1b: int = 600,
    lr: float = 4e-3,
    anchor_w: float = 0.04,
    seed: int = 42,
) -> dict:
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    b_blob = corpus.blob
    all_idxs = [i for i, s in enumerate(b_blob["speakers"]) if s == speaker]
    sel_enroll = [i for i in all_idxs if b_blob["splits"][i] == "train" and int(b_blob["frames"][i]) >= 80]
    eval_pool = [i for i in all_idxs if b_blob["splits"][i] != "train"]
    assert sel_enroll and eval_pool, f"Missing train/val splits for {speaker}"
    acc_sec = sum(int(b_blob["frames"][i]) for i in sel_enroll) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K)

    calib = dict(ck["speaker_stats"][speaker])

    def _override_phrase_std(pb_dict: dict, batch_idxs: list[int]) -> None:
        mu_raw = torch.tensor([float(b_blob["mu_u"][i]) for i in batch_idxs], device=dev, dtype=torch.float32)
        rm_raw = torch.tensor([float(b_blob["rmed_u"][i]) for i in batch_idxs], device=dev, dtype=torch.float32)
        pb_dict["phrase_std"] = torch.stack(
            [
                (mu_raw - float(calib["mu_mean"])) / float(calib["mu_std"]),
                (rm_raw - float(calib["rmed_mean"])) / float(calib["rmed_std"]),
            ],
            dim=-1,
        )

    sid = torch.tensor([int(ck["spk_to_id"][speaker])], device=dev, dtype=torch.long)
    with torch.no_grad():
        vc_base, _, _ = model.speaker_controls(sid, noise_std=0.0)
    m_before = eval_speaker_controls(model, corpus, eval_pool, vc_base, dev, save_dir=None, tag="before")
    print(f"[polish] {speaker} ({acc_sec / 60.0:.1f}m, {len(sel_enroll)} tr / {len(eval_pool)} val) BEFORE={m_before}", flush=True)

    mr_loss = MultiResSpectralLoss44k().to(dev)
    hf_env = HighBandEnvelopeLoss44k().to(dev)
    crisp_l = CrispnessLoss44k(1024, 256).to(dev)
    quiet_l = QuietRegionLoss44k(1024, 512).to(dev)
    curv_l = YINAlignedHarmonicCurvatureLoss44k().to(dev)

    ctx_frames = 16
    crop_frames = 64
    total_f = crop_frames + ctx_frames

    disc = Discriminators44k().to(dev)
    warm_loaded = False
    if isinstance(ck.get("disc"), dict):
        disc.load_state_dict(ck["disc"], strict=True)
        warm_loaded = True
    disc.train()
    opt_d = torch.optim.AdamW(
        disc.parameters(),
        lr=1e-4 if warm_loaded else 2e-4,
        betas=(0.8, 0.99),
        weight_decay=1e-4,
        fused=(dev.type == "cuda"),
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as io_pool:
        eff_warmup = 20 if warm_loaded else 100
        for _ in range(eff_warmup):
            opt_d.zero_grad(set_to_none=True)
            picks = rng.choice(sel_enroll, size=min(8, len(sel_enroll)), replace=False).tolist()
            ab = build_full_utterance_acoustic_batch(corpus, picks, crop_frames, ctx_frames, 480, dev, rng, io_pool)
            s_off_w = int(ab.get("score_ctx", ctx_frames))
            s0_w = s_off_w * HOP_LENGTH_44K
            s1_w = (s_off_w + crop_frames) * HOP_LENGTH_44K
            vc_w = VoiceControls(**{k: getattr(vc_base, k).expand(len(picks), *([-1] * (getattr(vc_base, k).ndim - 1))) for k in vc_base.__dataclass_fields__})
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pred_w, _, _, _ = forward_full_utterance_and_head_crop(model, ab, vc_w, total_f, return_gains=False)
                pred_w = pred_w[:, :, s0_w:s1_w]
            gt_w = ab["gt_wav"][:, :, s0_w:s1_w]
            aug_w = sample_pair_aug(gt_w.shape[0], rng, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                r_outs, _ = disc.forward_single(gt_w * aug_w)
                f_outs, _ = disc.forward_single(pred_w * aug_w)
                d_loss = discriminator_hinge_loss(r_outs, f_outs, critic_weights=CRITIC_WEIGHTS_44K)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()

        with torch.no_grad():
            d_dur = vc_base.dur_bias.detach().clone().requires_grad_(True)
            d_phr = vc_base.phrase_bias.detach().clone().requires_grad_(True)
            d_v = vc_base.v_bias.detach().clone().requires_grad_(True)
            d_fl = vc_base.flow_g_bias.detach().clone().requires_grad_(True)
            d_adin = vc_base.ad_in_bias.detach().clone().requires_grad_(True)
            d_adg = torch.atanh((torch.log(vc_base.ad_out_scale.detach()) / ENROLL_FILM_LOG_BOUND).clamp(-0.98, 0.98)).requires_grad_(True)
            d_adb = vc_base.ad_out_bias.detach().clone().requires_grad_(True)
            d_trin = vc_base.tr_in_bias.detach().clone().requires_grad_(True)
            d_pw1g = torch.atanh((torch.log(vc_base.tr_pw1_scale.detach()) / ENROLL_FILM_LOG_BOUND).clamp(-0.98, 0.98)).requires_grad_(True)
            d_pw1b = vc_base.tr_pw1_bias.detach().clone().requires_grad_(True)
            d_pw2g = torch.atanh((torch.log(vc_base.tr_pw2_scale.detach()) / ENROLL_FILM_LOG_BOUND).clamp(-0.98, 0.98)).requires_grad_(True)
            d_pw2b = vc_base.tr_pw2_bias.detach().clone().requires_grad_(True)
            d_hdsub = vc_base.hd_sub_bias.detach().clone().requires_grad_(True)
            d_eqh = torch.zeros((1, ENROLL_EQ_KNOTS), device=dev, requires_grad=True)
            d_eqn = torch.zeros((1, ENROLL_EQ_KNOTS), device=dev, requires_grad=True)

        raw_params = [d_dur, d_phr, d_v, d_fl, d_adin, d_adg, d_adb, d_trin, d_pw1g, d_pw1b, d_pw2g, d_pw2b, d_hdsub, d_eqh, d_eqn]
        anchors = [p.detach().clone() for p in raw_params]
        opt_b = torch.optim.Adam(raw_params, lr=lr, fused=(dev.type == "cuda"))
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(steps_t1b, 1), eta_min=lr * 0.1)

        def build_vc_b(B: int) -> tuple[VoiceControls, torch.Tensor]:
            eq_h = F.interpolate((ENROLL_HEAD_EQ_BOUND * torch.tanh(d_eqh))[:, None, :], size=N_BINS_44K, mode="linear", align_corners=True)[:, 0, :]
            eq_n = F.interpolate((ENROLL_HEAD_EQ_BOUND * torch.tanh(d_eqn))[:, None, :], size=N_BINS_44K, mode="linear", align_corners=True)[:, 0, :]
            raw_eq_n = (vc_base.hd_eq_n_513.detach() + eq_n).clamp(-ENROLL_HEAD_EQ_BOUND, ENROLL_HEAD_EQ_BOUND)
            clamped_eq_n = torch.cat([raw_eq_n[:, :70].clamp_max(0.0), raw_eq_n[:, 70:]], dim=-1)
            return (
                VoiceControls(
                    dur_bias=d_dur.expand(B, -1),
                    phrase_bias=d_phr.expand(B, -1),
                    v_bias=d_v.expand(B, -1),
                    flow_g_bias=d_fl.expand(B, -1),
                    ad_in_bias=d_adin.expand(B, -1),
                    ad_out_scale=torch.exp(ENROLL_FILM_LOG_BOUND * torch.tanh(d_adg)).expand(B, -1),
                    ad_out_bias=d_adb.expand(B, -1),
                    tr_in_bias=d_trin.expand(B, -1),
                    tr_pw1_scale=torch.exp(ENROLL_FILM_LOG_BOUND * torch.tanh(d_pw1g)).expand(B, -1, -1),
                    tr_pw1_bias=d_pw1b.expand(B, -1, -1),
                    tr_pw2_scale=torch.exp(ENROLL_FILM_LOG_BOUND * torch.tanh(d_pw2g)).expand(B, -1, -1),
                    tr_pw2_bias=d_pw2b.expand(B, -1, -1),
                    hd_sub_bias=d_hdsub.expand(B, -1),
                    hd_eq_h_513=(vc_base.hd_eq_h_513.detach() + eq_h).clamp(-ENROLL_HEAD_EQ_BOUND, ENROLL_HEAD_EQ_BOUND).expand(B, -1),
                    hd_eq_n_513=clamped_eq_n.expand(B, -1),
                ),
                raw_eq_n,
            )

        for _ in range(1, steps_t1b + 1):
            picks = rng.choice(sel_enroll, size=min(8, len(sel_enroll)), replace=False).tolist()
            vc, raw_eq_n = build_vc_b(len(picks))
            ab = build_full_utterance_acoustic_batch(corpus, picks, crop_frames, ctx_frames, 480, dev, rng, io_pool)
            s_off = int(ab.get("score_ctx", ctx_frames))
            s0_samp = s_off * HOP_LENGTH_44K
            s1_samp = (s_off + crop_frames) * HOP_LENGTH_44K
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pred_raw, _, g_h, g_n = forward_full_utterance_and_head_crop(model, ab, vc, total_f, return_gains=True)
                pred = pred_raw[:, :, s0_samp:s1_samp]
            gt = ab["gt_wav"][:, :, s0_samp:s1_samp]

            opt_d.zero_grad(set_to_none=True)
            aug_d = sample_pair_aug(gt.shape[0], rng, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                r_outs, _ = disc.forward_single(gt * aug_d)
                f_outs, _ = disc.forward_single(pred.detach() * aug_d)
                d_loss = discriminator_hinge_loss(r_outs, f_outs, critic_weights=CRITIC_WEIGHTS_44K)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()

            opt_b.zero_grad(set_to_none=True)
            lm, ll = mr_loss(pred, gt)
            lh = hf_env(pred, gt)
            lc = crisp_l(pred, gt)
            lq = quiet_l(pred, gt)
            _, f0_hz_gt_c = model.shared_physical_prosody_features(
                ab["voiced_crop"][:, s_off : s_off + crop_frames],
                ab["f0_st_crop"][:, s_off : s_off + crop_frames],
                ab["rms_crop"][:, s_off : s_off + crop_frames],
            )
            l_curv = curv_l(pred, gt, f0_hz_gt_c, ab["voiced_crop"][:, s_off : s_off + crop_frames])
            l_env = log_rms_envelope_loss_44k(pred, gt, win_len=512, hop_len=128)
            _, l_qgn = compute_voiced_hnr_and_quiet_gain_loss(
                g_h, g_n, ab["voiced_crop"], ab["gt_wav"], s_off, crop_frames=crop_frames
            )
            pb = corpus.collate_planner_batch(picks, dev, rng=rng, dur_noise_std=0.0)
            _override_phrase_std(pb, picks)
            l_plan, _ = compute_planner_losses(model, pb, vc)
            reg = sum((p - a).square().mean() for p, a in zip(raw_params, anchors, strict=True))
            eq_smooth = (
                (d_eqh[:, 2:] - 2.0 * d_eqh[:, 1:-1] + d_eqh[:, :-2]).square().mean()
                + (d_eqn[:, 2:] - 2.0 * d_eqn[:, 1:-1] + d_eqn[:, :-2]).square().mean()
            )
            eq_n_low_boost = F.relu(raw_eq_n[0, :70]).square().mean()
            disc.requires_grad_(False)
            aug_g = sample_pair_aug(gt.shape[0], rng, dev)
            try:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    with torch.no_grad():
                        _, r_feats_g = disc.forward_single(gt * aug_g)
                    f_outs_g, f_feats_g = disc.forward_single(pred * aug_g)
                    g_adv = generator_hinge_loss(f_outs_g, critic_weights=CRITIC_WEIGHTS_44K)
                    g_fm = feature_matching_loss(r_feats_g, f_feats_g, critic_weights=CRITIC_WEIGHTS_44K)
            finally:
                disc.requires_grad_(True)
            loss = (
                30.0 * lm
                + 1.5 * ll
                + 2.5 * lh
                + 3.0 * lc
                + 3.5 * l_curv
                + 2.0 * l_env
                + 2.0 * lq
                + 0.5 * l_qgn
                + 1.0 * eq_n_low_boost
                + 1.0 * g_adv
                + 2.5 * g_fm
                + l_plan
                + anchor_w * reg
                + 0.1 * eq_smooth
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_params, 2.0)
            opt_b.step()
            sched_b.step()

        with torch.no_grad():
            vc_t1b, _ = build_vc_b(1)
        m_after = eval_speaker_controls(model, corpus, eval_pool, vc_t1b, dev, save_dir=None, tag="tier1b")

    vc_cpu = VoiceControls(**{k: getattr(vc_t1b, k).detach().cpu().float() for k in vc_t1b.__dataclass_fields__})
    st_dir = staging_root / f"{speaker}_tier1b"
    export_voice_staging(vc_cpu, calib, speaker, st_dir, base_sha256)
    out_pack = packs_root / f"{speaker}_tier1b.rvvoice"
    subprocess.run([str(pack_bin), "--voice", "--fp16", str(st_dir), str(out_pack)], check=True)
    assert out_pack.stat().st_size == 30208
    elapsed = time.time() - t0
    print(f"[polish] {speaker} AFTER ({elapsed:.1f}s)={m_after} -> {out_pack.name}", flush=True)
    return dict(speaker=speaker, elapsed_s=round(elapsed, 1), before=m_before, after=m_after)


def main() -> None:
    scratch = Path(os.environ.get("RUNEVOX_SCRATCH", "/scratch/runevox"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", nargs="+", required=True)
    ap.add_argument("--ckpt", type=Path, default=scratch / "runevox_v8/base_v8_v5_qat/base_v8_qat_best.pt")
    ap.add_argument("--corpus", type=Path, default=scratch / "datasets/studio_44k_v85/corpus_v8_v3.pt")
    ap.add_argument("--out-dir", type=Path, default=scratch / "runevox_v8/voice_roster_v85")
    ap.add_argument("--pack-bin", type=Path, default=REPO_ROOT / "target/release/runevox-pack-v8")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--anchor-w", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    staging_root = args.out_dir / "vctk_tier1b_staging"
    packs_root = args.out_dir / "vctk_tier1b_packs"
    staging_root.mkdir(parents=True, exist_ok=True)
    packs_root.mkdir(parents=True, exist_ok=True)

    corpus = MultiSpeakerCorpusV8(args.corpus)
    raw = args.ckpt.read_bytes()
    base_sha256 = hashlib.sha256(raw).hexdigest()
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    model = RuneVoxV8Base(
        num_train_speakers=len(ck["spk_to_id"]),
        planner_dropout=0.0,
        acoustic_dropout=0.0,
    ).to(dev).eval()
    model.load_state_dict(strip_qat_wrappers_sd(ck["ema"]), strict=True)
    n_w8 = apply_w8_ptq_folded_v8_inplace(model)
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[polish] Loaded frozen W8A8 base ({n_w8} W8 tensors) on {dev} for {args.speakers}", flush=True)

    summary = []
    for spk in args.speakers:
        summary.append(
            polish_seen_speaker(
                model, ck, base_sha256, corpus, spk, dev, staging_root, packs_root, args.pack_bin,
                steps_t1b=args.steps, lr=args.lr, anchor_w=args.anchor_w, seed=args.seed,
            )
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== DONE -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
