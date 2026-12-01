"""Folded W8A8 Quantization-Aware Training (QAT) & PTQ verification for RuneVox v8 (`RuneVoxV8Base`).

Wraps all 53 W8A8 linear/pointwise matrices (`25` planner + `3` adapter + `17` trunk + `8` head)
using `QuantLinear1x1Wrapper` matching the exact v8 export folds:
- `adapter.out_norm` is folded per-voice into `ad_out_scale` (so `trunk.in_proj` has `in_fold=None`).
- `head.up_proj` folds `head.in_norm`, `head.cond_proj` folds `head.sub_norm`, and
  `head.blocks.i.pw2` folds `head.blocks.i.gamma`.
- Runs 8,000–10,000 steps of W8A8 QAT fine-tuning (low LR, GAN active, EMA) so deployed INT8
  weights match FP32 quality tightly, then checks W8A8 vs FP32 delta on held-out multi-speaker eval!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from research.runevox_v6.quant import QuantLinear1x1Wrapper
from research.runevox_v7.quant import (
    _is_quant_head_2d_pw,
    _set_module_attr,
    is_v7_unified_w8_param,
    wrap_v7_planner_w8a8_inplace,
)
from research.stage2_v5.model import ModelEMA
from research.stage2_v5.train import make_smooth_f0_jitter
from research.vocos_v4.losses import (
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    sample_pair_aug,
)

from .losses44k import (
    CRITIC_WEIGHTS_44K,
    AntiWrappingPhaseLoss44k,
    Discriminators44k,
    HighBandEnvelopeLoss44k,
    MultiResSpectralLoss44k,
    QuietRegionLoss44k,
    YINAlignedHarmonicCurvatureLoss44k,
    log_rms_envelope_loss_44k,
)
from .model_v8 import RuneVoxV8Base
from .source44k import HOP_LENGTH_44K
from .train_planner_v8 import MultiSpeakerCorpusV8
from .train_unified_v8 import (
    AsyncBatchPrefetcher,
    batch_predicted_prosody_exposure_v8,
    compute_voiced_hnr_and_quiet_gain_loss,
    evaluate_multispeaker_44k,
    filter_corpus_clean_speakers,
    forward_full_utterance_and_head_crop,
    prune_short_utterances,
)


def wrap_v8_for_qat_inplace(model: RuneVoxV8Base, quantize_planner: bool = True) -> dict:
    """Wrap all 53 (or 28 acoustic-only) W8A8 matrices in `RuneVoxV8Base` with exact export folds."""
    n_planner = wrap_v7_planner_w8a8_inplace(model.planner) if quantize_planner else 0
    n_acoustic = 0

    for mod_name, root in (("adapter", model.adapter), ("trunk", model.trunk), ("head", model.head)):
        targets: list[tuple[str, nn.Module, int | None, nn.Parameter | None, nn.Parameter | None]] = []
        for full_name, child in root.named_modules():
            if not full_name or isinstance(child, QuantLinear1x1Wrapper) or full_name.endswith(".inner") or ".inner." in full_name:
                continue
            if not isinstance(child, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                continue

            in_slice_end: int | None = None
            in_fold_param: nn.Parameter | None = None
            out_fold_param: nn.Parameter | None = None

            if mod_name == "adapter" and full_name == "in_proj":
                in_slice_end = 192
            elif mod_name == "trunk" and full_name == "in_proj":
                # In v8, adapter.out_norm folds into per-voice ad_out_scale, NOT trunk.in_proj!
                in_slice_end = 192
            elif mod_name == "head" and full_name == "up_proj":
                in_fold_param = root.in_norm.weight
            elif mod_name == "head" and full_name == "cond_proj":
                in_fold_param = root.sub_norm.weight
            elif mod_name == "head" and _is_quant_head_2d_pw(full_name, child):
                if full_name.startswith("blocks.") and full_name.endswith(".pw2"):
                    blk_idx = int(full_name.split(".")[1])
                    blk = root.blocks[blk_idx]
                    if hasattr(blk, "gamma"):
                        out_fold_param = blk.gamma
            elif is_v7_unified_w8_param(mod_name, f"{full_name}.weight", child.weight):
                pass
            else:
                continue

            targets.append((full_name, child, in_slice_end, in_fold_param, out_fold_param))

        for full_name, child, in_slice_end, in_fold_param, out_fold_param in targets:
            _set_module_attr(
                root,
                full_name,
                QuantLinear1x1Wrapper(
                    child,
                    w_bits=8,
                    a_bits=8,
                    in_slice_end=in_slice_end,
                    in_fold_param=in_fold_param,
                    out_fold_param=out_fold_param,
                ),
            )
            n_acoustic += 1

    return dict(n_wrapped=n_planner + n_acoustic, n_planner=n_planner, n_acoustic=n_acoustic)


def apply_w8_ptq_folded_v8_inplace(model: RuneVoxV8Base) -> int:
    info = wrap_v8_for_qat_inplace(model, quantize_planner=True)
    with torch.no_grad():
        for mod_name, root in (
            ("planner", model.planner),
            ("adapter", model.adapter),
            ("trunk", model.trunk),
            ("head", model.head),
        ):
            for name, p in root.named_parameters():
                clean = name.replace(".inner.", ".")
                if p.ndim < 2:
                    continue
                if mod_name == "adapter" and clean == "in_proj.weight":
                    # Only side_proj slice [:, 256:] is archived separately as FP16; [:, 192:256] is folded with ac_emb.
                    p.data[:, 256:].copy_(p.data[:, 256:].half().to(p.dtype))
                elif mod_name == "adapter" and clean == "ac_emb.weight":
                    continue
                elif mod_name == "trunk" and clean == "in_proj.weight":
                    p.data[:, 192:].copy_(p.data[:, 192:].half().to(p.dtype))
                elif not is_v7_unified_w8_param(mod_name, clean, p):
                    p.data.copy_(p.data.half().to(p.dtype))
    return int(info["n_wrapped"])


def strip_qat_wrappers_sd(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.replace(".inner.", "."): v for k, v in sd.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, default=Path("/scratch/runevox/runevox_v8/base_v8_v3/base_v8_best.pt"))
    ap.add_argument("--corpus", type=Path, default=Path("/scratch/runevox/datasets/multispeaker_44k/corpus_v8_v2.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/runevox/runevox_v8/base_v8_v3_qat"))
    ap.add_argument("--steps", type=int, default=8_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--head-crops", type=int, default=16)
    ap.add_argument("--gan-crops", type=int, default=8)
    ap.add_argument("--min-spk-snr", type=float, default=38.0)
    ap.add_argument("--eval-every", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    crop_f, ctx_f = 64, 16
    total_f = crop_f + ctx_f
    corpus = MultiSpeakerCorpusV8(args.corpus)
    filter_corpus_clean_speakers(corpus, args.min_spk_snr)
    prune_short_utterances(corpus, total_f)
    clean_spks = {corpus.id_to_spk[s] for s in (*corpus.core_sids, *corpus.donor_sids)}

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    if ck["spk_to_id"] != corpus.spk_to_id:
        raise ValueError("Checkpoint spk_to_id does not match corpus spk_to_id")
    model = RuneVoxV8Base(num_train_speakers=len(ck["spk_to_id"]), planner_dropout=0.0, acoustic_dropout=0.02).to(dev)
    model.load_state_dict(strip_qat_wrappers_sd(ck["ema"]), strict=True)

    # First benchmark FP32 vs zero-shot PTQ W8A8!
    m_fp32 = evaluate_multispeaker_44k(model, corpus, dev, allowed_speakers=clean_spks)
    model_ptq = copy.deepcopy(model)
    n_w8 = apply_w8_ptq_folded_v8_inplace(model_ptq)
    m_ptq = evaluate_multispeaker_44k(model_ptq, corpus, dev, allowed_speakers=clean_spks)
    del model_ptq
    print(f"[qat-v8] pre-QAT FP32={m_fp32} | zero-shot PTQ ({n_w8} W8A8)={m_ptq}", flush=True)

    # Freeze planner, wrap acoustic (adapter + trunk + head) for QAT
    for mod in (model.planner, model.spk_plan_emb, model.cond.plan_proj):
        for p in mod.parameters():
            p.requires_grad_(False)
    model.planner.eval()

    qinfo = wrap_v8_for_qat_inplace(model, quantize_planner=False)
    print(f"[qat-v8] wrapped {qinfo} for acoustic W8A8 QAT", flush=True)

    ac_params = [p for p in model.parameters() if p.requires_grad]
    ema = ModelEMA(model, decay=0.998)
    disc = Discriminators44k().to(dev)
    has_warm_disc = "disc" in ck and ck["disc"] is not None
    if has_warm_disc:
        disc.load_state_dict(ck["disc"], strict=True)
        print("[qat-v8] warm-started Discriminators44k from base checkpoint (GAN active from step 1!)", flush=True)
    mr_loss = MultiResSpectralLoss44k().to(dev)
    hf_env = HighBandEnvelopeLoss44k().to(dev)
    quiet_l = QuietRegionLoss44k(1024, 512).to(dev)
    curv_l = YINAlignedHarmonicCurvatureLoss44k().to(dev)

    use_fused = dev.type == "cuda"
    opt_g = torch.optim.AdamW(ac_params, lr=8e-5, betas=(0.8, 0.99), weight_decay=1e-4, fused=use_fused)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1e-4, betas=(0.8, 0.99), weight_decay=1e-4, fused=use_fused)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=1e-5)

    best_mel = 1e9
    t0 = time.time()
    rng = np.random.default_rng(args.seed + 7)
    log_rows = [dict(step=0, fp32=m_fp32, ptq=m_ptq)]

    prefetcher = AsyncBatchPrefetcher(
        corpus, args.batch_size, crop_f, ctx_f, max_utt_frames=512,
        seed=args.seed + 77, core_ratio=0.55, queue_size=4, io_workers=8,
    )
    try:
        for step in range(1, args.steps + 1):
            model.train()
            model.planner.eval()
            disc.train()

            batch = prefetcher.next_batch(dev)
            vc, _, s_ac = model.speaker_controls(batch["spk_ids"], noise_std=0.015)

            with torch.no_grad():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    h_phone_det = model.planner.encode_linguistic(
                        batch["phones"], batch["pclass"], batch["side_feats_22"], batch["phone_mask"]
                    )
                v_tr = batch["voiced_full"].clone()
                f0_tr = batch["f0_st_full"].clone()
                rms_tr = batch["rms_full"].clone()
                B_cur, T_cur = v_tr.shape
                jit = make_smooth_f0_jitter(B_cur, T_cur, 0.10, dev)
                apply_j = torch.from_numpy(rng.random(B_cur) < 0.50).to(dev)
                f0_tr = (f0_tr + jit * apply_j[:, None].float()).clamp(-2.0, 42.0) * v_tr
                exp_indices = np.flatnonzero(rng.random(B_cur) < 0.25)
                if len(exp_indices) > 0:
                    batch_predicted_prosody_exposure_v8(
                        model, corpus, batch, vc, h_phone_det, exp_indices, v_tr, f0_tr, rms_tr,
                        flow_steps=4, prosody_temp=0.70, spk_stats=ck["speaker_stats"],
                    )

            nh = min(args.head_crops, batch["gt_wav"].shape[0])
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pred_full, _, g_h, g_n = forward_full_utterance_and_head_crop(
                    model, batch, vc, total_f, return_gains=True, head_crops=nh,
                    h_phone_det=h_phone_det, v_tr_full=v_tr, f0_tr_full=f0_tr, rms_tr_full=rms_tr,
                )
            nh_eff = pred_full.shape[0]
            s_off = int(batch.get("score_ctx", ctx_f))
            s0_samp = s_off * HOP_LENGTH_44K
            s1_samp = (s_off + crop_f) * HOP_LENGTH_44K
            pred_crop = pred_full[:, :, s0_samp:s1_samp]
            gt_crop = batch["gt_wav"][:nh_eff, :, s0_samp:s1_samp]
            ng = min(args.gan_crops, nh_eff)

            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            aug_d = sample_pair_aug(ng, rng, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                r_outs, f_outs, _, _ = disc(gt_crop[:ng] * aug_d, pred_crop[:ng].detach() * aug_d)
                d_loss = discriminator_hinge_loss(r_outs, f_outs, critic_weights=CRITIC_WEIGHTS_44K)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            l_mel, l_lin = mr_loss(pred_crop, gt_crop)
            l_hf = hf_env(pred_crop, gt_crop)
            l_qt = quiet_l(pred_crop, gt_crop)
            _, f0_hz_gt_crop = model.shared_physical_prosody_features(
                batch["voiced_crop"][:nh_eff, s_off : s_off + crop_f],
                batch["f0_st_crop"][:nh_eff, s_off : s_off + crop_f],
                batch["rms_crop"][:nh_eff, s_off : s_off + crop_f],
            )
            l_curv = curv_l(pred_crop, gt_crop, f0_hz_gt_crop, batch["voiced_crop"][:nh_eff, s_off : s_off + crop_f])
            l_env = log_rms_envelope_loss_44k(pred_crop, gt_crop, win_len=512, hop_len=128)
            _, l_qgn = compute_voiced_hnr_and_quiet_gain_loss(
                g_h, g_n, batch["voiced_crop"][:nh_eff], batch["gt_wav"][:nh_eff], s_off, crop_frames=crop_f
            )
            g_loss = (
                40.0 * l_mel
                + 2.0 * l_lin
                + 2.5 * l_hf
                + 3.5 * l_curv
                + 2.0 * l_env
                + 2.5 * l_qt
                + 0.5 * l_qgn
                + 0.01 * s_ac.square().mean()
            )

            gan_w = 1.0 if has_warm_disc else (min(1.0, (step - 500) / 1000.0) if step >= 500 else 0.0)
            if gan_w > 0.0:
                for p in disc.parameters():
                    p.requires_grad_(False)
                aug_g = sample_pair_aug(ng, rng, dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    with torch.no_grad():
                        _, r_feats_g = disc.forward_single(gt_crop[:ng] * aug_g)
                    f_outs_g, f_feats_g = disc.forward_single(pred_crop[:ng] * aug_g)
                    l_adv = generator_hinge_loss(f_outs_g, critic_weights=CRITIC_WEIGHTS_44K)
                    l_fm = feature_matching_loss(r_feats_g, f_feats_g, critic_weights=CRITIC_WEIGHTS_44K)
                g_loss = g_loss + gan_w * (1.0 * l_adv + 2.5 * l_fm)

            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(ac_params, 2.0)
            opt_g.step()
            ema.update(model)
            sched_g.step()
            sched_d.step()

            if step % 500 == 0 or step == 1:
                print(
                    f"[qat-v8] step={step:4d}/{args.steps} ({step/max(time.time()-t0,1e-3):.1f} it/s) | "
                    f"mel={l_mel.item():.3f} curv={l_curv.item():.3f} env={l_env.item():.3f} hf={l_hf.item():.3f} "
                    f"qt={l_qt.item():.3f} qgn={l_qgn.item():.3f} d={d_loss.item():.2f}",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                eval_m = RuneVoxV8Base(num_train_speakers=len(ck["spk_to_id"]), planner_dropout=0.0, acoustic_dropout=0.0).to(dev)
                eval_m.load_state_dict(strip_qat_wrappers_sd(ema.ema.state_dict()), strict=True)
                apply_w8_ptq_folded_v8_inplace(eval_m)
                wav_dir = (args.out_dir / f"wavs_w8_step{step}") if step == args.steps else None
                m_w8 = evaluate_multispeaker_44k(eval_m, corpus, dev, save_wav_dir=wav_dir, allowed_speakers=clean_spks)
                del eval_m
                m_w8["step"] = step
                m_w8["elapsed_s"] = round(time.time() - t0, 1)
                log_rows.append(m_w8)
                print(f"[qat-v8 W8A8 EVAL @ {step}] {json.dumps(m_w8)}", flush=True)
                if m_w8["mel128_l1"] < best_mel:
                    best_mel = m_w8["mel128_l1"]
                    torch.save(
                        dict(
                            step=step,
                            spk_to_id=ck["spk_to_id"],
                            trained_ac_speakers=sorted(clean_spks),
                            speaker_stats=ck["speaker_stats"],
                            ema=strip_qat_wrappers_sd(ema.ema.state_dict()),
                            disc=disc.state_dict(),
                            metrics_w8=m_w8,
                            pre_qat_fp32=m_fp32,
                            pre_qat_ptq=m_ptq,
                        ),
                        args.out_dir / "base_v8_qat_best.pt",
                    )
                (args.out_dir / "eval_log.json").write_text(json.dumps(log_rows, indent=2) + "\n")
    finally:
        prefetcher.close()

    print(f"[qat-v8] FINISHED in {(time.time()-t0)/60:.1f} min | best_w8_mel128_l1={best_mel:.4f} (pre-QAT FP32={m_fp32['mel128_l1']}, PTQ={m_ptq['mel128_l1']})", flush=True)


if __name__ == "__main__":
    main()
