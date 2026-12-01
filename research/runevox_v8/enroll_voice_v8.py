"""Frozen-base `.rvvoice` plug-in voice enrollment for unseen speakers (Tier 1a latent + Tier 1b direct FiLM).

Freezes EVERY weight of `RuneVoxV8Base` (`planner`, `adapter`, `trunk`, `head`, `cond`) and enrolls
a strictly held-out speaker on a target enrollment budget (e.g. `10 min`, `1 h`, or `full`),
evaluating on a strictly disjoint held-out book/split:
  - Stage A (Tier 1a, `< 1 KB` on disk): optimizes `(s_plan [16], s_ac [48])` with L2 prior ->
    produces initial `VoiceControls`.
  - Stage B (Tier 1b, `26.5 KB` on disk, `0` extra hot-path MACs!): directly fine-tunes the
    bounded `VoiceControls` (`dur_bias, phrase_bias, v_bias, flow_g_bias, ad_*, tr_*, hd_*`)
    anchored with L2 regularization around Stage A's `VoiceControls`!
Exports both `.rvvoice` tensor dict and held-out `44.1 kHz` GT vs Tier 1a vs Tier 1b WAVs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from research.runevox_v7.features import extract_phone_side_features_v7, phone_classes_np
from research.stage2_v3.features import build_frame_expansion_indices
from research.vocos_v4.features import MEL_FLOOR, periodic_hann
from research.vocos_v4.losses import (
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    sample_pair_aug,
)

from .losses44k import (
    CRITIC_WEIGHTS_44K,
    AntiWrappingPhaseLoss44k,
    CrispnessLoss44k,
    Discriminators44k,
    HighBandEnvelopeLoss44k,
    MultiResSpectralLoss44k,
    QuietRegionLoss44k,
    YINAlignedHarmonicCurvatureLoss44k,
    log_rms_envelope_loss_44k,
    slaney_mel_basis_44k,
)
from .model_v8 import (
    FILM_LOG_BOUND,
    HEAD_EQ_BOUND,
    HEAD_EQ_KNOTS,
    RuneVoxV8Base,
    S_AC_DIM,
    S_PLAN_DIM,
    TRUNK_BLOCKS,
    TRUNK_DIM,
    TRUNK_EXP,
    VoiceControls,
)
from .source44k import HOP_LENGTH_44K, N_BINS_44K, SAMPLE_RATE_44K
from .qat_v8 import apply_w8_ptq_folded_v8_inplace, strip_qat_wrappers_sd
from .train_planner_v8 import MultiSpeakerCorpusV8, compute_planner_losses
from .train_unified_v8 import (
    build_full_utterance_acoustic_batch,
    compute_voiced_hnr_and_quiet_gain_loss,
    forward_full_utterance_and_head_crop,
)

# Tier 1b enrollment bounds (well inside Rust `.rvvoice` schema bounds: |bias|<=32, scale in [0.05, 8.0])
ENROLL_FILM_LOG_BOUND = 0.50  # 1 + gamma in [0.607, 1.649]
ENROLL_HEAD_EQ_BOUND = 1.10   # +/- ~9.5 dB log-amplitude spectral tilt/air EQ (0 extra MACs!)
ENROLL_EQ_KNOTS = 64


def _clip_crispness_stats(wav: np.ndarray, sr: int = SAMPLE_RATE_44K) -> tuple[np.ndarray, float, float]:
    n, hop = 1024, 512
    if len(wav) < n + hop:
        return np.zeros(6, dtype=np.float64), 0.0, 0.0
    w = np.hanning(n).astype(np.float32)
    frames = [wav[i : i + n] * w for i in range(0, len(wav) - n + 1, hop)]
    spec = np.abs(np.fft.rfft(np.stack(frames), axis=-1)) + 1e-8
    psd = spec**2
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    bands = ((0, 1000), (1000, 4000), (4000, 8000), (8000, 12000), (12000, 16000), (16000, 22050))
    b_db = np.array([10.0 * np.log10(psd[:, (freqs >= lo) & (freqs < hi)].mean() + 1e-12) for lo, hi in bands])
    hf_m = (freqs >= 4000) & (freqs < 16000)
    hf_env = 10.0 * np.log10(psd[:, hf_m].mean(axis=1) + 1e-12)
    hf_mod = float(np.std(np.diff(hf_env)))
    hf_flux = float(np.mean(np.abs(np.diff(np.log(spec[:, hf_m]), axis=0))))
    return b_db, hf_mod, hf_flux


@torch.inference_mode()
def eval_speaker_controls(
    model: RuneVoxV8Base,
    corpus: MultiSpeakerCorpusV8,
    eval_idxs: list[int],
    vc_single: VoiceControls,
    device: torch.device,
    save_dir: Path | None = None,
    tag: str = "tier1",
) -> dict:
    model.eval()
    mr_loss = MultiResSpectralLoss44k().to(device)
    hf_env = HighBandEnvelopeLoss44k().to(device)
    win2048 = periodic_hann(2048, dtype=torch.float32).to(device)
    basis128 = slaney_mel_basis_44k(2048, 128).to(device)
    pad2048 = (2048 - HOP_LENGTH_44K) // 2

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    b_blob = corpus.blob
    p_off, f_off = b_blob["phone_offsets"], b_blob["frame_offsets"]
    mel_l1s, mrs, henvs = [], [], []
    gt_bands, pr_bands = [], []
    gt_mods, pr_mods, gt_fluxes, pr_fluxes = [], [], [], []

    if len(eval_idxs) > 24:
        sel_eval = [eval_idxs[int(i)] for i in np.linspace(0, len(eval_idxs) - 1, 24)]
    else:
        sel_eval = list(eval_idxs)

    start_frames = b_blob.get("start_frames")
    for k, idx in enumerate(sel_eval):
        T = int(b_blob["frames"][idx])
        sf0 = int(start_frames[idx]) if start_frames is not None else 0
        gt, _ = sf.read(b_blob["wav_paths"][idx], start=sf0 * HOP_LENGTH_44K, frames=T * HOP_LENGTH_44K, dtype="float32")
        if gt.ndim > 1:
            gt = gt.mean(axis=1)
        p0, p1 = int(p_off[idx]), int(p_off[idx + 1])
        f0, f1 = int(f_off[idx]), int(f_off[idx + 1])
        ph = b_blob["phones_flat"][p0:p1].astype(np.int64)
        du = b_blob["durations_flat"][p0:p1].astype(np.int64)
        p_idx, tim = build_frame_expansion_indices(du)

        ph_t = torch.from_numpy(ph)[None].to(device)
        pc_t = torch.from_numpy(phone_classes_np(ph))[None].to(device)
        s22_t = torch.from_numpy(extract_phone_side_features_v7(ph))[None].to(device)
        pm_t = torch.ones((1, len(ph)), dtype=torch.bool, device=device)
        h_phone = model.planner.encode_linguistic(ph_t, pc_t, s22_t, pm_t)
        h_ac = model.adapter(h_phone, ph_t, s22_t, pm_t, vc_single)
        h_exp = torch.gather(h_ac, 1, torch.from_numpy(p_idx[:T])[None, :, None].to(device).expand(1, T, model.adapter.out_dim))

        f0_t = torch.from_numpy(b_blob["f0_st_flat"][f0:f1].astype(np.float32))[None].to(device)
        v_t = torch.from_numpy(b_blob["voiced_flat"][f0:f1].astype(np.float32))[None].to(device)
        r_t = torch.from_numpy(b_blob["log_rms_flat"][f0:f1].astype(np.float32))[None].to(device)
        pros, f0_hz = model.shared_physical_prosody_features(v_t, f0_t, r_t)
        tim_t = torch.from_numpy(tim[:T])[None].to(device)
        frame_in = torch.cat([h_exp, pros.to(h_exp.dtype), tim_t.to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
        frame_in = model.shift_frame_input_lookahead(frame_in)
        z, _ = model.trunk(frame_in, vc_single, states=None)
        pred = model.head.forward_conditioned(z, f0_hz, v_t, [500 + k], vc_single)[0, 0].float()
        gt_t = torch.from_numpy(gt[: pred.numel()]).to(device)
        pred = pred[: gt_t.numel()]

        lm, _ = mr_loss(pred[None, None], gt_t[None, None])
        mrs.append(float(lm.item()))
        henvs.append(float(hf_env(pred[None, None], gt_t[None, None]).item()))

        sp_g = torch.stft(F.pad(gt_t[None, None], (pad2048, pad2048), mode="reflect")[0, 0], 2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True)
        sp_p = torch.stft(F.pad(pred[None, None], (pad2048, pad2048), mode="reflect")[0, 0], 2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True)
        mg = torch.matmul(basis128, sp_g.abs()).clamp_min(MEL_FLOOR).log()
        mp = torch.matmul(basis128, sp_p.abs()).clamp_min(MEL_FLOOR).log()
        mel_l1s.append(float((mp - mg).abs().mean().item()))
        gb, gm, gf = _clip_crispness_stats(gt_t.cpu().numpy())
        pb_, pm_, pf_ = _clip_crispness_stats(pred.cpu().numpy())
        gt_bands.append(gb)
        pr_bands.append(pb_)
        gt_mods.append(gm)
        pr_mods.append(pm_)
        gt_fluxes.append(gf)
        pr_fluxes.append(pf_)

        if save_dir is not None and k < 4:
            gt_p = save_dir / f"eval_{k:02d}_gt.wav"
            if not gt_p.exists():
                sf.write(str(gt_p), gt_t.cpu().numpy(), SAMPLE_RATE_44K, subtype="PCM_16")
            sf.write(str(save_dir / f"eval_{k:02d}_{tag}.wav"), pred.clamp(-0.99, 0.99).cpu().numpy(), SAMPLE_RATE_44K, subtype="PCM_16")

    band_delta_db = [round(float(p - g), 2) for p, g in zip(np.mean(pr_bands, axis=0), np.mean(gt_bands, axis=0), strict=True)]
    return dict(
        mel128_l1=round(float(np.mean(mel_l1s)), 4),
        mr_mel=round(float(np.mean(mrs)), 4),
        hf_env=round(float(np.mean(henvs)), 4),
        band_delta_db=band_delta_db,
        hf_mod_ratio=round(float(np.mean(pr_mods) / max(np.mean(gt_mods), 1e-6)), 3),
        hf_flux_ratio=round(float(np.mean(pr_fluxes) / max(np.mean(gt_fluxes), 1e-6)), 3),
    )


def enroll_unseen_speaker(
    base_ckpt: Path,
    corpus_path: Path,
    speaker: str,
    out_dir: Path,
    budget_minutes: float = 60.0,
    steps_t1a: int = 400,
    steps_t1b: int = 600,
    disc_warmup: int = 100,
    use_gan: bool = True,
    use_w8: bool = False,
    seed: int = 42,
) -> dict:
    torch.use_deterministic_algorithms(False)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = MultiSpeakerCorpusV8(corpus_path)
    raw_ckpt = base_ckpt.read_bytes()
    base_sha256 = hashlib.sha256(raw_ckpt).hexdigest()
    ck = torch.load(io.BytesIO(raw_ckpt), map_location="cpu", weights_only=False)
    model = RuneVoxV8Base(num_train_speakers=len(ck["spk_to_id"]), planner_dropout=0.0, acoustic_dropout=0.0).to(dev)
    model.load_state_dict(strip_qat_wrappers_sd(ck["ema"]), strict=True)
    if use_w8:
        apply_w8_ptq_folded_v8_inplace(model)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    all_idxs = corpus.unseen_by_spk[speaker]
    enroll_pool = [i for i in all_idxs if corpus.blob["splits"][i] == "train" and int(corpus.blob["frames"][i]) >= 80]
    eval_pool = [i for i in all_idxs if corpus.blob["splits"][i] != "train"]
    assert enroll_pool and eval_pool, f"Missing train/eval books for unseen speaker {speaker}"

    # Subsample enrollment pool to requested budget_minutes
    rng.shuffle(enroll_pool)
    sel_enroll = []
    acc_sec = 0.0
    for idx in enroll_pool:
        dur = int(corpus.blob["frames"][idx]) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K)
        if acc_sec >= budget_minutes * 60.0 and len(sel_enroll) >= 16:
            break
        sel_enroll.append(idx)
        acc_sec += dur

    # Estimate speaker calibration stats directly from enrollment audio (no leakage from outside budget!)
    mus = [float(corpus.blob["mu_u"][i]) for i in sel_enroll if corpus.blob["has_pitch"][i]]
    rmeds = [float(corpus.blob["rmed_u"][i]) for i in sel_enroll]
    f0_voiced_all = []
    f_off = corpus.blob["frame_offsets"]
    for i in sel_enroll:
        f0_s, f1_s = int(f_off[i]), int(f_off[i + 1])
        vm = corpus.blob["voiced_flat"][f0_s:f1_s] > 0.5
        if vm.any():
            f0_voiced_all.append(corpus.blob["f0_st_flat"][f0_s:f1_s][vm])
    mu_mean = float(np.mean(mus)) if mus else 18.0
    if f0_voiced_all:
        cat_f0 = np.concatenate(f0_voiced_all)
        f0_p005 = float(np.percentile(cat_f0, 0.5))
        f0_p995 = float(np.percentile(cat_f0, 99.5))
        if f0_p005 >= f0_p995:
            f0_p005, f0_p995 = mu_mean - 10.0, mu_mean + 10.0
    else:
        f0_p005, f0_p995 = mu_mean - 10.0, mu_mean + 10.0
    calib = dict(
        mu_mean=mu_mean,
        mu_std=float(max(np.std(mus), 0.8)) if mus else 2.0,
        rmed_mean=float(np.mean(rmeds)),
        rmed_std=float(max(np.std(rmeds), 0.2)),
        f0_p005_st=f0_p005,
        f0_p995_st=f0_p995,
    )

    def _override_enroll_phrase_std(pb_dict: dict, batch_idxs: list[int]) -> None:
        mu_raw = torch.tensor([float(corpus.blob["mu_u"][i]) for i in batch_idxs], device=dev, dtype=torch.float32)
        rm_raw = torch.tensor([float(corpus.blob["rmed_u"][i]) for i in batch_idxs], device=dev, dtype=torch.float32)
        pb_dict["phrase_std"] = torch.stack(
            [
                (mu_raw - float(calib["mu_mean"])) / float(calib["mu_std"]),
                (rm_raw - float(calib["rmed_mean"])) / float(calib["rmed_std"]),
            ],
            dim=-1,
        )

    mr_loss = MultiResSpectralLoss44k().to(dev)
    hf_env = HighBandEnvelopeLoss44k().to(dev)
    crisp_l = CrispnessLoss44k(1024, 256).to(dev)
    quiet_l = QuietRegionLoss44k(1024, 512).to(dev)
    curv_l = YINAlignedHarmonicCurvatureLoss44k().to(dev)

    # Stage A: Tier 1a compact latent optimization (s_plan [16], s_ac [48])
    s_plan = torch.zeros((1, S_PLAN_DIM), device=dev, requires_grad=True)
    s_ac = torch.zeros((1, S_AC_DIM), device=dev, requires_grad=True)
    opt_a = torch.optim.Adam([s_plan, s_ac], lr=2e-2, fused=(dev.type == "cuda"))
    ctx_frames = 16
    crop_frames = 64
    total_f = crop_frames + ctx_frames

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as io_pool:
        for step in range(1, steps_t1a + 1):
            opt_a.zero_grad(set_to_none=True)
            picks = rng.choice(sel_enroll, size=min(8, len(sel_enroll)), replace=False).tolist()
            vc = model.cond(s_plan.expand(len(picks), -1), s_ac.expand(len(picks), -1))
            # Full-utterance trunk acoustic loss (matches true 69-frame RF at inference)
            ab = build_full_utterance_acoustic_batch(corpus, picks, crop_frames, ctx_frames, 480, dev, rng, io_pool)
            s_off = int(ab.get("score_ctx", ctx_frames))
            s0_samp = s_off * HOP_LENGTH_44K
            s1_samp = (s_off + crop_frames) * HOP_LENGTH_44K
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pred_raw, _, g_h, g_n = forward_full_utterance_and_head_crop(model, ab, vc, total_f, return_gains=True)
                pred = pred_raw[:, :, s0_samp:s1_samp]
            gt = ab["gt_wav"][:, :, s0_samp:s1_samp]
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
            # Planner loss (standardized strictly with enrollment-budget calibration!)
            pb = corpus.collate_planner_batch(picks, dev, rng=rng, dur_noise_std=0.0)
            _override_enroll_phrase_std(pb, picks)
            l_plan, _ = compute_planner_losses(model, pb, vc, s_plan=s_plan)
            loss = (
                40.0 * lm
                + 2.0 * ll
                + 2.5 * lh
                + 2.5 * lc
                + 3.5 * l_curv
                + 2.0 * l_env
                + 2.0 * lq
                + 0.5 * l_qgn
                + l_plan
                + 0.02 * s_ac.square().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([s_plan, s_ac], 2.0)
            opt_a.step()

        vc_t1a = model.cond(s_plan.detach(), s_ac.detach())
        m_t1a = eval_speaker_controls(model, corpus, eval_pool, vc_t1a, dev, save_dir=out_dir / "wavs", tag="tier1a")

        # Stage B: Tier 1b direct VoiceControls fine-tuning (29.5 KB FP16, 0 extra MACs!)
        # Warm-start MPD+MRD from the studio-clean base checkpoint (when saved) + CrispnessLoss44k
        # so the 13k free FiLM/EQ knobs preserve full 44.1 kHz sparkle without cloning room hiss!
        disc: Discriminators44k | None = None
        opt_d: torch.optim.Optimizer | None = None
        if use_gan:
            disc = Discriminators44k().to(dev)
            warm_loaded = False
            if isinstance(ck.get("disc"), dict):
                try:
                    disc.load_state_dict(ck["disc"], strict=True)
                    warm_loaded = True
                except Exception as e:
                    print(f"[enroll-v8] warm-start disc skipped ({e}); training critic from scratch", flush=True)
            disc.train()
            opt_d = torch.optim.AdamW(
                disc.parameters(),
                lr=1e-4 if warm_loaded else 2e-4,
                betas=(0.8, 0.99),
                weight_decay=1e-4,
                fused=(dev.type == "cuda"),
            )
            eff_warmup = min(disc_warmup, 20) if warm_loaded else disc_warmup
            # Warm up critic on real enrollment audio vs frozen Stage A voice so gradients are calibrated from step 1
            for _ in range(eff_warmup):
                opt_d.zero_grad(set_to_none=True)
                picks = rng.choice(sel_enroll, size=min(8, len(sel_enroll)), replace=False).tolist()
                ab = build_full_utterance_acoustic_batch(corpus, picks, crop_frames, ctx_frames, 480, dev, rng, io_pool)
                s_off_w = int(ab.get("score_ctx", ctx_frames))
                s0_w = s_off_w * HOP_LENGTH_44K
                s1_w = (s_off_w + crop_frames) * HOP_LENGTH_44K
                vc_w = model.cond(s_plan.detach().expand(len(picks), -1), s_ac.detach().expand(len(picks), -1))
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
            d_dur = vc_t1a.dur_bias.detach().clone().requires_grad_(True)
            d_phr = vc_t1a.phrase_bias.detach().clone().requires_grad_(True)
            d_v = vc_t1a.v_bias.detach().clone().requires_grad_(True)
            d_fl = vc_t1a.flow_g_bias.detach().clone().requires_grad_(True)
            d_adin = vc_t1a.ad_in_bias.detach().clone().requires_grad_(True)
            d_adg = torch.atanh((torch.log(vc_t1a.ad_out_scale.detach()) / ENROLL_FILM_LOG_BOUND).clamp(-0.98, 0.98)).requires_grad_(True)
            d_adb = vc_t1a.ad_out_bias.detach().clone().requires_grad_(True)
            d_trin = vc_t1a.tr_in_bias.detach().clone().requires_grad_(True)
            d_pw1g = torch.atanh((torch.log(vc_t1a.tr_pw1_scale.detach()) / ENROLL_FILM_LOG_BOUND).clamp(-0.98, 0.98)).requires_grad_(True)
            d_pw1b = vc_t1a.tr_pw1_bias.detach().clone().requires_grad_(True)
            d_pw2g = torch.atanh((torch.log(vc_t1a.tr_pw2_scale.detach()) / ENROLL_FILM_LOG_BOUND).clamp(-0.98, 0.98)).requires_grad_(True)
            d_pw2b = vc_t1a.tr_pw2_bias.detach().clone().requires_grad_(True)
            d_hdsub = vc_t1a.hd_sub_bias.detach().clone().requires_grad_(True)
            d_eqh = torch.zeros((1, ENROLL_EQ_KNOTS), device=dev, requires_grad=True)
            d_eqn = torch.zeros((1, ENROLL_EQ_KNOTS), device=dev, requires_grad=True)

        raw_params = [d_dur, d_phr, d_v, d_fl, d_adin, d_adg, d_adb, d_trin, d_pw1g, d_pw1b, d_pw2g, d_pw2b, d_hdsub, d_eqh, d_eqn]
        anchors = [p.detach().clone() for p in raw_params]
        opt_b = torch.optim.Adam(raw_params, lr=4e-3, fused=(dev.type == "cuda"))
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(steps_t1b, 1), eta_min=4e-4)

        def build_vc_b(B: int) -> tuple[VoiceControls, torch.Tensor]:
            eq_h = F.interpolate((ENROLL_HEAD_EQ_BOUND * torch.tanh(d_eqh))[:, None, :], size=N_BINS_44K, mode="linear", align_corners=True)[:, 0, :]
            eq_n = F.interpolate((ENROLL_HEAD_EQ_BOUND * torch.tanh(d_eqn))[:, None, :], size=N_BINS_44K, mode="linear", align_corners=True)[:, 0, :]
            raw_eq_n = (vc_t1a.hd_eq_n_513.detach() + eq_n).clamp(-ENROLL_HEAD_EQ_BOUND, ENROLL_HEAD_EQ_BOUND)
            # Hard non-positive bound below 3 kHz (bins 0..69) so Tier 1b can never boost broadband vowel/silence hiss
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
                    hd_eq_h_513=(vc_t1a.hd_eq_h_513.detach() + eq_h).clamp(-ENROLL_HEAD_EQ_BOUND, ENROLL_HEAD_EQ_BOUND).expand(B, -1),
                    hd_eq_n_513=clamped_eq_n.expand(B, -1),
                ),
                raw_eq_n,
            )

        for step in range(1, steps_t1b + 1):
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

            if disc is not None and opt_d is not None:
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
            # Include planner losses in Tier 1b so dur_bias/phrase_bias/v_bias/flow_g_bias also adapt!
            pb = corpus.collate_planner_batch(picks, dev, rng=rng, dur_noise_std=0.0)
            _override_enroll_phrase_std(pb, picks)
            l_plan, _ = compute_planner_losses(model, pb, vc)
            reg = sum((p - a).square().mean() for p, a in zip(raw_params, anchors, strict=True))
            # Smoothness on 64-knot EQ deltas (2nd finite difference) to avoid jagged spectral ringing
            eq_smooth = (
                (d_eqh[:, 2:] - 2.0 * d_eqh[:, 1:-1] + d_eqh[:, :-2]).square().mean()
                + (d_eqn[:, 2:] - 2.0 * d_eqn[:, 1:-1] + d_eqn[:, :-2]).square().mean()
            )
            # Keep pre-clamp < 3 kHz noise EQ from drifting positive against the hard non-positive bound
            eq_n_low_boost = F.relu(raw_eq_n[0, :70]).square().mean()
            g_adv_term = pred.sum() * 0.0
            if disc is not None:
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
                g_adv_term = 1.0 * g_adv + 2.5 * g_fm
            mel_w = 30.0 if disc is not None else 45.0
            loss = (
                mel_w * lm
                + 1.5 * ll
                + 2.5 * lh
                + 3.0 * lc
                + 3.5 * l_curv
                + 2.0 * l_env
                + 2.0 * lq
                + 0.5 * l_qgn
                + 1.0 * eq_n_low_boost
                + g_adv_term
                + l_plan
                + 0.04 * reg
                + 0.1 * eq_smooth
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_params, 2.0)
            opt_b.step()
            sched_b.step()

        vc_t1b, _ = build_vc_b(1)
        m_t1b = eval_speaker_controls(model, corpus, eval_pool, vc_t1b, dev, save_dir=out_dir / "wavs", tag="tier1b")

    res = dict(
        speaker=speaker,
        base_sha256=base_sha256,
        enroll_utts=len(sel_enroll),
        enroll_min=round(acc_sec / 60.0, 1),
        eval_utts=len(eval_pool),
        calib=calib,
        tier1a=m_t1a,
        tier1b=m_t1b,
    )
    torch.save(
        dict(
            speaker=speaker,
            base_sha256=base_sha256,
            calib=calib,
            s_plan=s_plan.detach().cpu(),
            s_ac=s_ac.detach().cpu(),
            vc_t1b={k: getattr(vc_t1b, k).detach().cpu().half() for k in vc_t1b.__dataclass_fields__},
        ),
        out_dir / f"{speaker}.rvvoice.pt",
    )
    (out_dir / "enroll_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[enroll-v8] {speaker} ({res['enroll_min']}m): Tier1a={m_t1a} | Tier1b={m_t1b}", flush=True)
    return res


def main() -> None:
    scratch = Path(os.environ.get("RUNEVOX_SCRATCH", "/scratch/runevox"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, default=scratch / "runevox_v8/base_v8_v3_qat/base_v8_qat_best.pt")
    ap.add_argument("--corpus", type=Path, default=scratch / "datasets/multispeaker_44k/corpus_v8_v2.pt")
    ap.add_argument("--speaker", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--budget-min", type=float, default=60.0)
    ap.add_argument("--steps-t1a", type=int, default=400)
    ap.add_argument("--steps-t1b", type=int, default=600)
    ap.add_argument("--disc-warmup", type=int, default=100)
    ap.add_argument("--no-gan", action="store_true")
    ap.add_argument("--w8", action="store_true")
    args = ap.parse_args()
    enroll_unseen_speaker(
        args.base_ckpt, args.corpus, args.speaker, args.out_dir,
        budget_minutes=args.budget_min, steps_t1a=args.steps_t1a, steps_t1b=args.steps_t1b,
        disc_warmup=args.disc_warmup, use_gan=(not args.no_gan), use_w8=args.w8,
    )


if __name__ == "__main__":
    main()
