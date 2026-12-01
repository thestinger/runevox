"""RuneVox v6 Rung 2–4 Unified End-to-End Acoustic-to-Waveform Trainer.

Trains `RuneVoxV6Unified` (frozen `PhonePlannerV5` + trainable `AcousticPhoneAdapterV5` + trainable
`UnifiedCausalTrunkV6` + trainable waveform head) directly against **real recorded LJSpeech 1.1 PCM**:
- Full-utterance `adapter + trunk` forward (`B=16`) provides exact full-history causal trunk states `z`
  for every waveform crop AND full-utterance training-only `aux_mel` supervision (dropped at export!).
- Per-utterance waveform crops (`ctx=16` frames of `z` + `crop=64` frames = `0.74 s`, exact `float64`
  prefix oscillator phase from frame 0 to `left`) train the entire `adapter -> trunk -> head` stack
  jointly with Multi-Res STFT, shift-invariant APNet2/PhaseGAN phase, 0-lag YIN harmonic curvature,
  hop-64 envelope, quiet-region penalty, and MPD+MRD Hinge GAN + Feature Matching!
- Smooth `f0_jitter_st` (default `0.08 st`) is applied ONLY to trunk `f0_std_in`, while the harmonic
  oscillator uses exact GT `f0_hz` (simultaneously matching planner-F0 robustness and formant invariance!).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

if __package__ != "research.runevox_v6":
    raise RuntimeError("Invoke via: ./research/runevox_v6/run.sh train_unified ...")

import numpy as np
import torch

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.features import (
    COMB_ST_MAX,
    COMB_ST_MIN,
    F0_REF_HZ,
    HOP_LENGTH,
    interpolate_rms_knots_continuous_batch,
)
from research.stage2_v3.train import configure_runtime
from research.stage2_v5.losses import (
    YINAlignedHarmonicCurvatureLoss,
    acoustic_mel_loss_v5,
    log_rms_envelope_loss,
)
from research.stage2_v5.model import ModelEMA
from research.stage2_v5.train import make_smooth_f0_jitter
from research.vocos_v4.data import ROOT, SEAL, load_wav_pcm16
from research.vocos_v4.discriminators import VocosV4Discriminators
from research.vocos_v4.losses import (
    MultiResSpectralLoss,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    sample_pair_aug,
)

from .eval_v6 import evaluate_unified_model
from .losses import AntiWrappingPhaseLoss, QuietRegionLoss
from .model import RuneVoxV6Unified
from .quant import estimate_quant_archive_mb, wrap_v6_for_quant_inplace
from .train import _collate_source_states, _lr_mult, _prefix_source_state


def train_unified(args):
    configure_runtime()
    dev = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    batch_rng = np.random.default_rng(args.seed ^ 0x51A7F601)

    out_dir = Path(args.out_dir)
    if (out_dir / "final.pt").exists() and not args.overwrite:
        raise FileExistsError(f"{out_dir / 'final.pt'} already exists (pass --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = Stage2V3Corpus(full_train=bool(args.full_train), device=args.device, verify_wav_hashes=False)
    rows = [json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
    rows_by_id = {r["id"]: r for r in rows}

    crop_f = int(args.crop_frames)
    ctx_f = 16
    min_frames = crop_f + ctx_f + 4
    train_items = [u for u in corpus.train_items if u.frames >= min_frames]
    if args.clean_f0_cache is not None:
        from .clean_f0 import CLEAN_F0_CACHE_VERSION

        cf = np.load(args.clean_f0_cache)
        ver = int(cf["cache_version"]) if "cache_version" in cf else 1
        if ver != CLEAN_F0_CACHE_VERSION:
            raise ValueError(
                f"Incompatible clean F0 cache {args.clean_f0_cache}: version {ver} != expected "
                f"{CLEAN_F0_CACHE_VERSION}. Rebuild via: ./research/runevox_v6/run.sh clean_f0 --overwrite"
            )
        n_clean = 0
        for u in train_items:
            kf, kv = f"{u.id}__f0", f"{u.id}__v"
            if kf in cf and kv in cf:
                u.f0_st_frame = cf[kf].astype(np.float32)
                u.voiced_frame = (cf[kv] > 0.5).astype(np.bool_)
                n_clean += 1
        print(f"[v6-unified:{args.head}] applied octave-clean F0 cache v{ver} ({n_clean}/{len(train_items)} train utts) from {args.clean_f0_cache}", flush=True)
    print(
        f"[v6-unified:{args.head}] full_train={args.full_train} train_items={len(train_items)} "
        f"crop={crop_f} ctx={ctx_f} bsz={args.batch_size} crops={args.wave_crops} L={args.input_lookahead}",
        flush=True,
    )

    t_load = time.perf_counter()
    pcm_cache: dict[str, np.ndarray] = {}
    for u in train_items:
        row = rows_by_id[u.id]
        pcm_cache[u.id] = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"])
    print(f"[v6-unified:{args.head}] cached {len(pcm_cache)} PCM16 waves in RAM in {time.perf_counter()-t_load:.1f}s", flush=True)

    model = RuneVoxV6Unified(
        head_name=args.head,
        planner_dropout=0.0,
        acoustic_dropout=0.05,
        input_lookahead=int(args.input_lookahead),
    ).to(dev)
    model.set_prosody_stats(corpus.prosody_stats)

    ws_info = {}
    if args.resume_unified is not None:
        st_u = torch.load(args.resume_unified, map_location="cpu", weights_only=True)
        src_full = bool(st_u.get("cfg", {}).get("full_train", False))
        if src_full and not args.full_train:
            raise ValueError(
                f"Refusing to resume full_train checkpoint {args.resume_unified} without --full-train "
                "(would evaluate in-sample on s2_cal/s2_confirm and mislabel saved cfg.full_train)"
            )
        model.load_state_dict(st_u["ema"] if "ema" in st_u else st_u["model"], strict=True)
        ws_info["resume_unified"] = str(args.resume_unified)
        print(f"[v6-unified] resumed unified weights from {args.resume_unified}", flush=True)
    else:
        if args.warmstart_s2 is not None:
            ws_info["s2"] = model.load_stage2_v5_warmstart(args.warmstart_s2, allow_full_train=bool(args.full_train))
            print(f"[v6-unified] warm-started Stage2V5 planner+adapter+trunk from {args.warmstart_s2}: {ws_info['s2']}", flush=True)
        if args.warmstart_head is not None:
            ws_info["head"] = model.load_head_warmstart(args.warmstart_head, transfer_2d_only=not args.head_full_transfer)
            print(f"[v6-unified] warm-started head from {args.warmstart_head}: {ws_info['head']}", flush=True)

    if args.quant_mode != "none":
        qinfo = wrap_v6_for_quant_inplace(model, mode=args.quant_mode, group_size=int(args.quant_group_size))
        qinfo["archive_mb"] = estimate_quant_archive_mb(model, mode=args.quant_mode, group_size=int(args.quant_group_size))
        ws_info["quant"] = qinfo
        print(f"[v6-unified] enabled QAT {args.quant_mode}: {qinfo}", flush=True)

    # Freeze phone planner (same decoupled design unanimously chosen in 4-lab debate)
    for p in model.planner.parameters():
        p.requires_grad_(False)
    model.planner.eval()

    ema = ModelEMA(model, decay=args.ema_decay)
    disc = VocosV4Discriminators().to(dev)

    # Parameter groups: higher LR on newly-initializing head projections during warmup/joint training
    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim < 2
            or "norm" in name
            or "bias" in name
            or "emb" in name
            or "dw" in name
            or "gamma" in name
            or "freq_pos" in name
            or "static_rot" in name
        ):
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    fused = dev.type == "cuda"
    opt_g = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.8, 0.99),
        fused=fused,
    )
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(0.8, 0.99), weight_decay=0.0, fused=fused)

    mr_loss = MultiResSpectralLoss().to(dev)
    phase_loss = AntiWrappingPhaseLoss(512, 128).to(dev)
    curv_loss = YINAlignedHarmonicCurvatureLoss().to(dev)
    quiet_loss = QuietRegionLoss(512, 256).to(dev)

    sr = model.size_report()
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg["size_report"] = sr
    cfg["warmstart"] = ws_info
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(
        f"[v6-unified:{args.head}] UNIFIED={sr['params']['total']:,} params, "
        f"{sr['w8a32_mb']:.2f} MB W8, {sr['learned_macs_per_frame']/1e6:.2f}M MAC/frame",
        flush=True,
    )

    train_log = (out_dir / "train.jsonl").open("w")
    val_log = (out_dir / "val.jsonl").open("w")
    t0 = time.perf_counter()
    win_steps = 0
    last_ev = None

    for step in range(args.steps):
        model.planner.eval()
        model.adapter.train()
        model.trunk.train()
        model.head.train()
        disc.train()

        lr_mul = _lr_mult(step, args.steps, warmup=args.warmup, min_ratio=0.10)
        for pg in opt_g.param_groups:
            pg["lr"] = args.lr * lr_mul
        for pg in opt_d.param_groups:
            pg["lr"] = args.d_lr * lr_mul

        # Sample full-utterance batch (jitter_prob=0.0 so frame alignments match cached PCM16 1-to-1!)
        idxs = rng.integers(0, len(train_items), size=args.batch_size)
        b_items = [train_items[int(i)] for i in idxs]
        batch = corpus.collate_items(b_items, device=dev, rng=batch_rng, jitter_prob=0.0)
        B, T_max = batch["phone_idx"].shape
        use_bf16 = dev.type == "cuda"

        # 1. Frozen planner + conditioning prep
        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                ctx = model.planner.encode_context(
                    batch["phones"], batch["side_feats"], batch["phone_mask"], batch["phone_lens"],
                    batch["is_stress"], batch["is_sep"],
                )
            h_phone_det = ctx["h_phone"].detach()
            v_in = batch["voiced_frame"].float() * batch["frame_mask"].float()

            # Apply smooth F0 jitter ONLY to trunk conditioning on 50% of batch (oscillator uses exact GT F0!)
            if args.f0_jitter_st > 0.0:
                jitter_st = make_smooth_f0_jitter(B, T_max, float(args.f0_jitter_st), dev)
                apply_j = torch.from_numpy(rng.random(B) < 0.50).to(dev)
                jitter_st = jitter_st * apply_j[:, None].float()
            else:
                jitter_st = torch.zeros((B, T_max), device=dev, dtype=torch.float32)

            f0_st_trunk = (batch["f0_st_frame"].float() + jitter_st).clamp(COMB_ST_MIN, COMB_ST_MAX) * v_in
            f0_std_trunk = (
                (f0_st_trunk - float(model.local_f0_mean.item())) / max(float(model.local_f0_std.item()), 1e-4)
            ) * v_in
            rms_in = interpolate_rms_knots_continuous_batch(
                batch["rms_knots_std"], batch["dur_acoustic"], batch["frame_lens"], phone_lens=batch["phone_lens"]
            ) * batch["frame_mask"].float()
            pros_in = torch.stack([v_in, f0_std_trunk, rms_in], dim=-1)

        # 2. Full-utterance Adapter + Unified Causal Trunk -> z [B, 256, T_max], aux_mel [B, 100, T_max]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            h_ac = model.adapter(h_phone_det, batch["phones"], batch["side_feats"], batch["phone_mask"])
            h_exp = torch.gather(h_ac, 1, batch["phone_idx"].unsqueeze(-1).expand(B, T_max, model.adapter.out_dim))
            frame_in = torch.cat([h_exp, pros_in.to(h_exp.dtype), batch["timing"].to(h_exp.dtype)], dim=-1)
            frame_in_cf = frame_in.transpose(1, 2).contiguous() * batch["frame_mask"][:, None, :].to(frame_in.dtype)
            if model.input_lookahead > 0:
                # Per-utterance valid-length lookahead shift (never pulls padding zeros from beyond valid T_b!)
                fl_np = batch["frame_lens"].cpu().numpy()
                shifted = frame_in_cf.clone()
                L = model.input_lookahead
                for b in range(B):
                    tb = int(fl_np[b])
                    if tb > L:
                        shifted[b, :, : tb - L] = frame_in_cf[b, :, L:tb]
                        shifted[b, :, tb - L : tb] = frame_in_cf[b, :, tb - 1 : tb]
                frame_in_cf = shifted
            z_full, aux_mel, _ = model.trunk(frame_in_cf, states=None, return_aux_mel=True)

        # 3. Extract waveform crops from `z_full` (`ctx_f=16` + `crop_f`) with exact prefix f64 oscillator phase
        n_crops = min(int(args.wave_crops), B)
        chosen_b = list(range(n_crops)) if n_crops == B else rng.choice(B, size=n_crops, replace=False).tolist()
        z_crops, f0_crops, v_crops, pcm_crops, states_b, seeds_b = [], [], [], [], [], []
        for b in chosen_b:
            u = b_items[b]
            s0 = int(rng.integers(ctx_f, u.frames - crop_f + 1))
            left = s0 - ctx_f
            right = s0 + crop_f
            f0_hz_all = float(F0_REF_HZ) * np.power(2.0, u.f0_st_frame.astype(np.float32) / 12.0)
            v_all = u.voiced_frame.astype(np.float32)
            states_b.append(_prefix_source_state(f0_hz_all, v_all, left, dev))
            z_crops.append(z_full[b, :, left:right])
            f0_crops.append(torch.from_numpy(f0_hz_all[left:right]))
            v_crops.append(torch.from_numpy(v_all[left:right]))
            seg = pcm_cache[u.id][s0 * HOP_LENGTH : right * HOP_LENGTH].astype(np.float32) / 32768.0
            pcm_crops.append(torch.from_numpy(seg))
            seeds_b.append(int(rng.integers(1, 1 << 31)))

        z_c = torch.stack(z_crops, dim=0)  # [C, 256, ctx+crop]
        f0_c = torch.stack(f0_crops, dim=0).to(dev, non_blocking=True)
        v_c = torch.stack(v_crops, dim=0).to(dev, non_blocking=True)
        gt_pcm = torch.stack(pcm_crops, dim=0).to(dev, non_blocking=True)[:, None, :]  # [C, 1, crop*256]
        src_st = _collate_source_states(states_b)

        core_off = ctx_f * HOP_LENGTH
        core_len = crop_f * HOP_LENGTH
        use_gan = step >= args.gan_start

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            w_full = model.head(z_c, f0_c, v_c, seeds_b, src_state=src_st)
        w_pred = w_full[:, :, core_off : core_off + core_len].float()

        # 4. Discriminator update
        d_loss_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            aug = sample_pair_aug(n_crops, rng, dev)
            r_log, _ = disc(gt_pcm * aug, use_bf16=use_bf16)
            f_log, _ = disc(w_pred.detach() * aug, use_bf16=use_bf16)
            l_d = discriminator_hinge_loss(r_log, f_log)
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            d_loss_val = float(l_d.detach().item())

        # 5. Unified Generator update (waveform losses + training-only aux mel anchor + GAN)
        opt_g.zero_grad(set_to_none=True)
        l_aux, _ = acoustic_mel_loss_v5(
            aux_mel, batch["mel_std"], batch["frame_mask"], voiced_frame=batch["voiced_frame"],
            raw_df_weight=0.25, raw_dt_voiced_weight=0.25,
        )
        l_mel, l_lin, _, _ = mr_loss(w_pred, gt_pcm)
        l_ph = phase_loss(w_pred, gt_pcm)
        l_curv = curv_loss(w_pred, gt_pcm, f0_c[:, ctx_f:], v_c[:, ctx_f:] > 0.5)
        l_env = log_rms_envelope_loss(w_pred, gt_pcm, hop_len=64)
        l_quiet = quiet_loss(w_pred, gt_pcm)

        loss_g = (
            args.aux_mel_weight * l_aux
            + 45.0 * l_mel
            + 2.0 * l_lin
            + args.phase_weight * l_ph
            + args.curv_weight * l_curv
            + 2.0 * l_env
            + 2.0 * l_quiet
        )

        g_adv_val, fm_val = 0.0, 0.0
        if use_gan:
            ramp = min(1.0, (step - args.gan_start + 1) / float(max(1, args.gan_ramp)))
            aug_g = sample_pair_aug(n_crops, rng, dev)
            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                _, r_fmaps = disc(gt_pcm * aug_g, use_bf16=use_bf16)
            f_log_g, f_fmaps = disc(w_pred * aug_g, use_bf16=use_bf16)
            l_adv = generator_hinge_loss(f_log_g)
            l_fm = feature_matching_loss(r_fmaps, f_fmaps)
            loss_g = loss_g + ramp * (1.0 * l_adv + 2.0 * l_fm)
            g_adv_val = float(l_adv.detach().item())
            fm_val = float(l_fm.detach().item())

        if not torch.isfinite(loss_g):
            raise RuntimeError(f"Nonfinite loss_g at step {step}: aux={l_aux} mel={l_mel} lin={l_lin} ph={l_ph} curv={l_curv}")
        loss_g.backward()
        if use_gan:
            for p in disc.parameters():
                p.requires_grad_(True)
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0))
        opt_g.step()
        if step < args.gan_start:
            ema.ema.load_state_dict(model.state_dict())
        else:
            ema.update(model)
        win_steps += 1

        step1 = step + 1
        if step1 % args.log_every == 0 or step1 == args.steps:
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, win_steps)
            eta = (args.steps - step1) * (ms / 1000.0) / 60.0
            row_log = dict(
                step=step1,
                aux=float(l_aux.detach().item()),
                mel=float(l_mel.detach().item()),
                lin=float(l_lin.detach().item()),
                ph=float(l_ph.detach().item()),
                curv=float(l_curv.detach().item()),
                env=float(l_env.detach().item()),
                quiet=float(l_quiet.detach().item()),
                D=d_loss_val, G=g_adv_val, fm=fm_val, gn=gn, ms=ms,
            )
            train_log.write(json.dumps(row_log) + "\n")
            train_log.flush()
            print(
                f"[v6-uni] {step1:5d}/{args.steps} aux={row_log['aux']:.3f} mel={row_log['mel']:.4f} "
                f"lin={row_log['lin']:.3f} ph={row_log['ph']:.3f} curv={row_log['curv']:.3f} "
                f"qtL={row_log['quiet']:.3f} D={d_loss_val:.3f} ms={ms:.1f} eta={eta:.1f}m",
                flush=True,
            )
            t0 = time.perf_counter()
            win_steps = 0

        val_split = ("none" if args.full_train else "s2_cal") if args.val_split == "auto" else args.val_split
        if val_split != "none" and (step1 % args.val_every == 0 or step1 == args.steps):
            val_items = dict(
                s2_cal=corpus.cal_items,
                s2_confirm=corpus.confirm_items,
                continuity=corpus.continuity_items,
            )[val_split]
            save_w = (out_dir / f"wavs_{val_split}") if step1 == args.steps else None
            ev = evaluate_unified_model(ema.ema, val_items, rows_by_id, dev, save_wav_dir=save_w)
            ev["step"] = step1
            ev["split"] = val_split
            last_ev = ev
            val_log.write(json.dumps(ev) + "\n")
            val_log.flush()
            print(
                f"  [VAL {val_split} {step1:5d}] OF mr={ev['of_mr_mel']:.4f} lin={ev['of_lin_stft']:.4f} "
                f"reMel={ev['of_re_mel_l1']:.4f} vcM={ev['of_vc_mid']:.4f} curv={ev['of_curv']:.4f} "
                f"q6={ev['of_q6_db']:+.2f}dB qt={ev['of_qt']}/{ev['e2e_qt']} OP_mr={ev['op_mr_mel']:.4f} "
                f"pop={ev['pop_of_mod']:.4f}/{ev['pop_e2e_mod']:.4f} "
                f"pErr={ev['pitch_err_075_st']:.2f}/{ev['pitch_err_135_st']:.2f}st stream={ev['stream_max_err']:.1e}",
                flush=True,
            )

        if args.ckpt_every > 0 and step1 % args.ckpt_every == 0 and step1 < args.steps:
            m_sd = {k.replace(".inner.", "."): v for k, v in model.state_dict().items()}
            e_sd = {k.replace(".inner.", "."): v for k, v in ema.ema.state_dict().items()}
            torch.save(dict(step=step1, cfg=cfg, model=m_sd, ema=e_sd), out_dir / f"step_{step1}.pt")

    m_sd = {k.replace(".inner.", "."): v for k, v in model.state_dict().items()}
    e_sd = {k.replace(".inner.", "."): v for k, v in ema.ema.state_dict().items()}
    torch.save(dict(step=args.steps, cfg=cfg, model=m_sd, ema=e_sd), out_dir / "final.pt")
    if last_ev is not None:
        (out_dir / f"eval_{last_ev['split']}.json").write_text(json.dumps(last_ev, indent=2))
    train_log.close()
    val_log.close()
    print(f"[v6-unified:{args.head}] COMPLETE -> {out_dir / 'final.pt'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--head", choices=("h512_subgain", "h512_v2_real", "h512_v2_complex", "h512_v3_real", "h512_v3_wide", "h512_hop128", "h256_4x", "slim_nsf_mrf"), required=True)
    p.add_argument("--val-split", choices=("auto", "s2_cal", "s2_confirm", "continuity", "none"), default="auto")
    p.add_argument("--warmstart-s2", type=Path, default=None, help="Stage 2 v5 checkpoint for planner+adapter+trunk warm-start")
    p.add_argument("--warmstart-head", type=Path, default=None, help="Optional Rung 1/1.5 MelBridgeVocoderV6 checkpoint")
    p.add_argument("--resume-unified", type=Path, default=None, help="Resume/fine-tune from an existing RuneVoxV6Unified checkpoint (e.g. for QAT)")
    p.add_argument("--quant-mode", choices=("none", "w8a8", "w4a8"), default="none")
    p.add_argument("--quant-group-size", type=int, default=32)
    p.add_argument("--head-full-transfer", action="store_true")
    p.add_argument("--input-lookahead", type=int, default=0)
    p.add_argument("--clean-f0-cache", type=Path, default=None, help="Optional octave-clean F0 .npz cache for training items")
    p.add_argument("--full-train", action="store_true")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--gan-start", type=int, default=3000)
    p.add_argument("--gan-ramp", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--wave-crops", type=int, default=16)
    p.add_argument("--crop-frames", type=int, default=64)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--d-lr", type=float, default=1.5e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--aux-mel-weight", type=float, default=1.5)
    p.add_argument("--phase-weight", type=float, default=0.5)
    p.add_argument("--curv-weight", type=float, default=2.0)
    p.add_argument("--f0-jitter-st", type=float, default=0.15)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--ckpt-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=260602)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()
    train_unified(args)


if __name__ == "__main__":
    main()
