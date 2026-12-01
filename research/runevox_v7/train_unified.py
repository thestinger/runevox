"""RuneVox v7 Phase 2 Unified End-to-End Acoustic-to-Waveform Refit + Predicted-Prosody Exposure + W8A8 QAT.

Trains `RuneVoxV7Unified` (frozen `PhonePlannerV7` + trainable `AcousticPhoneAdapterV7` + trainable
`UnifiedCausalTrunkV6(L=1)` + trainable `H512Hop128Head`) directly against real recorded LJSpeech PCM
using ultra-clean v7 F0 & voicing targets:
- Oscillator ALWAYS receives exact clean v7 GT `f0_hz` and GT `voiced` (0-lag paired PCM alignment).
- Trunk conditioning receives clean v7 GT prosody (+ smooth 0.10 st jitter) on 65% of batch and
  actual frozen-v7-planner predicted `v/f0/rms` (on the GT duration clock, ramped 0 -> 0.35) on 35%
  of batch, hardening trunk/head onset transitions against real planner errors!
- Optional `--quant-mode w8a8` enables exact ARM i8mm/sdot W8A8 QAT.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

if __package__ != "research.runevox_v7":
    raise RuntimeError("Invoke via: ./research/runevox_v7/run.sh train_unified ...")

import numpy as np
import torch

from research.runevox_v6.losses import AntiWrappingPhaseLoss, QuietRegionLoss
from research.runevox_v6.source import F0_MAX_HZ, F0_MIN_HZ, SourceState
from research.runevox_v6.train import _lr_mult
from research.stage2_v3.features import (
    COMB_ST_MAX,
    COMB_ST_MIN,
    F0_REF_HZ,
    HOP_LENGTH,
    SAMPLE_RATE,
    build_frame_expansion_indices,
    interpolate_voicing_logits_to_frames,
)
from research.stage2_v3.train import configure_runtime
from research.stage2_v5.losses import YINAlignedHarmonicCurvatureLoss, acoustic_mel_loss_v5, log_rms_envelope_loss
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

from .data import F0_KNOT_SCALE_ST, RMS_KNOT_SCALE, RuneVoxV7Corpus, default_v7_f0_cache_path
from .eval_v7 import evaluate_v7_unified
from .features import apply_voicing_morphology_np, render_shared_knots_np
from .model_unified import RuneVoxV7Unified
from .quant import wrap_v7_for_qat_inplace


def precompute_fast_utterance_cache(items: list) -> dict[str, dict]:
    """Precompute O(1)-lookup frame expansion, f0_hz, and exact cumulative f64 oscillator prefix states."""
    two_pi = 2.0 * math.pi
    scale = two_pi / float(SAMPLE_RATE)
    cache: dict[str, dict] = {}
    for u in items:
        pidx, tim = build_frame_expansion_indices(u.durations)
        a_fidx, a_tim = build_frame_expansion_indices(u.ac_span_dur)
        f0_hz = (float(F0_REF_HZ) * np.power(2.0, u.f0_st_frame.astype(np.float32) / 12.0)).astype(np.float32)
        v_f32 = u.voiced_frame.astype(np.float32)
        T = u.frames
        # Exact cumulative prefix state at every frame left in 0..=T (bit-identical to _prefix_source_state!)
        f0_c = np.clip(f0_hz.astype(np.float64), F0_MIN_HZ, F0_MAX_HZ)
        vf = np.clip(v_f32.astype(np.float64), 0.0, 1.0)
        phase_arr = np.zeros(T + 1, dtype=np.float64)
        prev_f_arr = np.full(T + 1, 180.0, dtype=np.float32)
        prev_v_arr = np.zeros(T + 1, dtype=np.float32)
        phi = 0.0
        prev_f = float(f0_c[0]) if T > 0 else 180.0
        prev_v = 0.0
        for t in range(T):
            is_v = vf[t] >= 0.5
            was_v = prev_v >= 0.5
            cur_f = float(f0_c[t]) if is_v else prev_f
            f_start = cur_f if (is_v and not was_v) else prev_f
            phi = (phi + scale * (127.5 * f_start + 128.5 * cur_f)) % two_pi
            prev_f = cur_f
            prev_v = float(vf[t])
            phase_arr[t + 1] = phi
            prev_f_arr[t + 1] = np.float32(prev_f)
            prev_v_arr[t + 1] = np.float32(prev_v)
        cache[u.id] = dict(
            pidx=pidx,
            tim=tim,
            a_fidx=a_fidx,
            a_u=a_tim[:, 0].astype(np.float32),
            f0_hz=f0_hz,
            v_f32=v_f32,
            phase_arr=phase_arr,
            prev_f_arr=prev_f_arr,
            prev_v_arr=prev_v_arr,
        )
    return cache


def collate_unified_batch(items: list, fast_cache: dict[str, dict], device: torch.device) -> dict:
    B = len(items)
    P_max = max(len(u.phones) for u in items)
    T_max = max(u.frames for u in items)

    phones = np.zeros((B, P_max), dtype=np.int64)
    pclass = np.zeros((B, P_max), dtype=np.int64)
    side_22 = np.zeros((B, P_max, 22), dtype=np.float32)
    phone_mask = np.zeros((B, P_max), dtype=np.bool_)
    phone_lens = np.zeros((B,), dtype=np.int64)
    is_stress = np.zeros((B, P_max), dtype=np.bool_)
    is_sep = np.zeros((B, P_max), dtype=np.bool_)

    phone_idx = np.zeros((B, T_max), dtype=np.int64)
    timing = np.zeros((B, T_max, 5), dtype=np.float32)
    frame_mask = np.zeros((B, T_max), dtype=np.bool_)
    frame_lens = np.zeros((B,), dtype=np.int64)
    voiced = np.zeros((B, T_max), dtype=np.bool_)
    f0_st = np.zeros((B, T_max), dtype=np.float32)
    log_rms = np.zeros((B, T_max), dtype=np.float32)
    mel_std = np.zeros((B, 100, T_max), dtype=np.float32)

    for b, u in enumerate(items):
        P = len(u.phones)
        T = u.frames
        fc = fast_cache[u.id]
        phones[b, :P] = u.phones
        pclass[b, :P] = u.pclass
        side_22[b, :P] = u.side_feats_22
        phone_mask[b, :P] = True
        phone_lens[b] = P
        is_stress[b, :P] = u.is_stress
        is_sep[b, :P] = u.is_sep

        phone_idx[b, :T] = fc["pidx"]
        timing[b, :T] = fc["tim"]
        frame_mask[b, :T] = True
        frame_lens[b] = T
        voiced[b, :T] = u.voiced_frame
        f0_st[b, :T] = u.f0_st_frame
        log_rms[b, :T] = u.log_rms_frame
        mel_std[b, :, :T] = u.mel_std.astype(np.float32)

    return dict(
        phones=torch.from_numpy(phones).to(device, non_blocking=True),
        pclass=torch.from_numpy(pclass).to(device, non_blocking=True),
        side_feats_22=torch.from_numpy(side_22).to(device, non_blocking=True),
        phone_mask=torch.from_numpy(phone_mask).to(device, non_blocking=True),
        phone_lens=torch.from_numpy(phone_lens).to(device, non_blocking=True),
        is_stress=torch.from_numpy(is_stress).to(device, non_blocking=True),
        is_sep=torch.from_numpy(is_sep).to(device, non_blocking=True),
        phone_idx=torch.from_numpy(phone_idx).to(device, non_blocking=True),
        timing=torch.from_numpy(timing).to(device, non_blocking=True),
        frame_mask=torch.from_numpy(frame_mask).to(device, non_blocking=True),
        frame_lens=torch.from_numpy(frame_lens).to(device, non_blocking=True),
        voiced_frame=torch.from_numpy(voiced).to(device, non_blocking=True),
        f0_st_frame=torch.from_numpy(f0_st).to(device, non_blocking=True),
        log_rms_frame=torch.from_numpy(log_rms).to(device, non_blocking=True),
        mel_std=torch.from_numpy(mel_std).to(device, non_blocking=True),
    )


@torch.no_grad()
def batch_predicted_prosody_exposure(
    planner,
    h_phone_det: torch.Tensor,
    base_mean: torch.Tensor,
    b_items: list,
    exp_indices: np.ndarray,
    fast_cache: dict[str, dict],
    v_tr: torch.Tensor,
    f0_tr: torch.Tensor,
    rms_tr: torch.Tensor,
    flow_steps: int = 4,
    prosody_temp: float = 0.85,
) -> None:
    """Run ONE batched GPU ProsodyFlow sample reusing already-computed `h_phone_det` (10x faster than serial loop)."""
    if len(exp_indices) == 0:
        return
    dev = h_phone_det.device
    M = len(exp_indices)
    sub_items = [b_items[int(i)] for i in exp_indices]
    N_max = max(len(u.ac_idx) for u in sub_items)
    T_max_s = max(u.frames for u in sub_items)

    ac_idx = np.zeros((M, N_max), dtype=np.int64)
    ac_mask = np.zeros((M, N_max), dtype=np.bool_)
    ac_lens = np.zeros((M,), dtype=np.int64)
    kn_mask = np.zeros((M, N_max + 1), dtype=np.bool_)
    ld_np = np.zeros((M, N_max + 1), dtype=np.float32)
    a_fidx = np.zeros((M, T_max_s), dtype=np.int64)
    a_u = np.zeros((M, T_max_s), dtype=np.float32)
    inv_log64 = 1.0 / math.log(64.0)

    for j, u in enumerate(sub_items):
        N = len(u.ac_idx)
        T = u.frames
        fc = fast_cache[u.id]
        ac_idx[j, :N] = u.ac_idx
        ac_mask[j, :N] = True
        ac_lens[j] = N
        kn_mask[j, : N + 1] = True
        ld_np[j, :N] = np.log(np.maximum(u.ac_span_dur.astype(np.float32), 1.0)) * inv_log64
        a_fidx[j, :T] = fc["a_fidx"]
        a_u[j, :T] = fc["a_u"]

    idx_t = torch.from_numpy(exp_indices.astype(np.int64)).to(dev)
    h_sub = h_phone_det[idx_t]
    base_sub = base_mean[idx_t]
    ac_idx_t = torch.from_numpy(ac_idx).to(dev)
    ac_mask_t = torch.from_numpy(ac_mask).to(dev)
    ac_lens_t = torch.from_numpy(ac_lens).to(dev)
    kn_mask_t = torch.from_numpy(kn_mask).to(dev)
    ld_t = torch.from_numpy(ld_np).to(dev)

    h_ac, h_kn = planner.gather_acoustic_with_eos(h_sub, ac_idx_t, ac_mask_t, ac_lens_t)
    v_knots = planner.decode_voicing_knots(h_ac, base_sub, ac_mask_t)
    v_logits = interpolate_voicing_logits_to_frames(
        v_knots, torch.from_numpy(a_fidx).to(dev), torch.from_numpy(a_u).to(dev), phone_mask=ac_mask_t
    ).cpu().numpy()

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        y_hat = planner.prosody_head.sample(
            h_kn, ld_t, base_sub, kn_mask_t, n_steps=flow_steps, tau=prosody_temp
        )
    y_np = y_hat.float().cpu().numpy()
    mu_np = (base_sub[:, 0].float() * planner.mu_std + planner.mu_mean).cpu().numpy()
    rm_np = (base_sub[:, 1].float() * planner.rmed_std + planner.rmed_mean).cpu().numpy()

    for j, b in enumerate(exp_indices):
        u = sub_items[j]
        N = len(u.ac_idx)
        T = u.frames
        v_bool = apply_voicing_morphology_np(v_logits[j, :T] > 0.0, min_voiced_run=2, max_uv_gap=2)
        k_f0 = mu_np[j] + np.concatenate([y_np[j, :N, 0:2].reshape(-1), y_np[j, N : N + 1, 0]]) * F0_KNOT_SCALE_ST
        k_rms = rm_np[j] + np.concatenate([y_np[j, :N, 2:4].reshape(-1), y_np[j, N : N + 1, 2]]) * RMS_KNOT_SCALE
        f0_c = render_shared_knots_np(k_f0, u.phones, u.durations, smooth=True)
        f0_r, _ = planner.soft_rail_f0_st(f0_c)
        f0_f = np.where(v_bool, f0_r, np.float32(0.0))
        rms_f = render_shared_knots_np(k_rms, u.phones, u.durations, smooth=True)
        v_tr[int(b), :T] = torch.from_numpy(v_bool.astype(np.float32)).to(dev, non_blocking=True)
        f0_tr[int(b), :T] = torch.from_numpy(f0_f).to(dev, non_blocking=True)
        rms_tr[int(b), :T] = torch.from_numpy(rms_f).to(dev, non_blocking=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--planner-ckpt", type=Path, required=True, help="Trained PhonePlannerV7 checkpoint")
    p.add_argument("--warmstart-v6", type=Path, default=None, help="Optional RuneVoxV6Unified checkpoint for trunk+head+adapter warmstart")
    p.add_argument("--resume-v7", type=Path, default=None, help="Resume RuneVoxV7Unified checkpoint (e.g. for W8A8 QAT)")
    p.add_argument("--decouple-adapter", action="store_true", help="Do not pass planner h_phone into AcousticPhoneAdapterV7")
    p.add_argument("--quant-mode", choices=("none", "w8a8"), default="none")
    p.add_argument("--full-train", action="store_true")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--gan-start", type=int, default=1500)
    p.add_argument("--gan-ramp", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--wave-crops", type=int, default=16)
    p.add_argument("--crop-frames", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.8e-4)
    p.add_argument("--d-lr", type=float, default=1.2e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--phase-weight", type=float, default=0.0)
    p.add_argument("--curv-weight", type=float, default=3.5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--pred-exposure-prob", type=float, default=0.30, help="Max prob of predicted trunk prosody exposure")
    p.add_argument("--f0-jitter-st", type=float, default=0.10)
    p.add_argument("--val-every", type=int, default=4000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=270799)
    p.add_argument("--compile", action="store_true", help="Use torch.compile on discriminators for faster GPU training")
    p.add_argument("--f0-cache", type=Path, default=default_v7_f0_cache_path())
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    if (args.out_dir / "final.pt").exists() and not args.overwrite:
        raise FileExistsError(f"{args.out_dir / 'final.pt'} exists (pass --overwrite)")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    configure_runtime()
    dev = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    corpus = RuneVoxV7Corpus(f0_cache_path=args.f0_cache, full_train=args.full_train, device="cpu")
    rows = {r["id"]: r for r in (json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines())}

    st_p = torch.load(args.planner_ckpt, map_location="cpu", weights_only=True)
    p_cfg = st_p["cfg"]
    if bool(p_cfg.get("full_train", False)) and not args.full_train:
        raise ValueError("Refusing to load full_train planner into non-full_train unified run!")
    if args.pred_exposure_prob > 0.0 and p_cfg.get("head") != "flow":
        raise ValueError(
            f"pred_exposure_prob={args.pred_exposure_prob} requires a 'flow' planner checkpoint, "
            f"got head={p_cfg.get('head')!r} (pass --pred-exposure-prob 0 for non-flow heads)"
        )

    model = RuneVoxV7Unified(
        planner_head=p_cfg["head"],
        planner_dim=int(p_cfg["dim"]),
        planner_exp=int(p_cfg["expansion"]),
        planner_side_dim=int(p_cfg["side_dim"]),
        planner_flow_dim=int(p_cfg.get("flow_dim", 128)),
        use_h_phone=not args.decouple_adapter,
        head_name="h512_hop128",
        input_lookahead=1,
        planner_dropout=0.0,
        acoustic_dropout=0.05,
    ).to(dev)
    model.set_v7_stats(corpus.stats)

    ws_info = {}
    if args.resume_v7 is not None:
        st_u = torch.load(args.resume_v7, map_location="cpu", weights_only=True)
        if bool(st_u.get("cfg", {}).get("full_train", False)) and not args.full_train:
            raise ValueError("Refusing to load full_train resume_v7 checkpoint into non-full_train run!")
        model.load_state_dict({k.replace(".inner.", "."): v for k, v in st_u["ema"].items()}, strict=True)
        ws_info["resume_v7"] = str(args.resume_v7)
    else:
        p_sd = dict(st_p["ema"])
        p_stats = p_cfg.get("stats", {})
        for key in ("local_rms_mean", "local_rms_std"):
            if key not in p_sd and key in p_stats:
                p_sd[key] = torch.tensor(float(p_stats[key]), dtype=torch.float32)
        model.planner.load_state_dict(p_sd, strict=True)
        ws_info["planner"] = str(args.planner_ckpt)
        if args.warmstart_v6 is not None:
            st_v6 = torch.load(args.warmstart_v6, map_location="cpu", weights_only=True)
            if bool(st_v6.get("cfg", {}).get("full_train", False)) and not args.full_train:
                raise ValueError("Refusing to load full_train warmstart_v6 checkpoint into non-full_train run!")
            ws_info["v6_acoustics"] = model.load_v6_acoustic_warmstart(args.warmstart_v6)
            print(f"[v7-uni] warm-started acoustics from {args.warmstart_v6}: {ws_info['v6_acoustics']}", flush=True)

    # Always keep planner frozen during unified acoustic training
    for param in model.planner.parameters():
        param.requires_grad_(False)
    model.planner.eval()

    if args.quant_mode == "w8a8":
        ws_info["quant"] = wrap_v7_for_qat_inplace(model, quantize_planner=True)
        print(f"[v7-uni] enabled W8A8 QAT (exact 53 folded matrices): {ws_info['quant']}", flush=True)

    ema = ModelEMA(model, decay=args.ema_decay)
    disc = VocosV4Discriminators().to(dev)
    disc_fn = torch.compile(disc) if (args.compile and dev.type == "cuda") else disc

    crop_f = int(args.crop_frames)
    ctx_f = 16
    min_frames = crop_f + ctx_f + 4
    train_items = [u for u in corpus.train_items if u.frames >= min_frames]

    t_load = time.perf_counter()
    pcm_cache: dict[str, np.ndarray] = {}
    for u in train_items:
        row = rows[u.id]
        pcm_cache[u.id] = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"])
    fast_cache = precompute_fast_utterance_cache(train_items)
    print(f"[v7-uni] cached {len(pcm_cache)} PCM16 waves + O(1) prefix states in {time.perf_counter()-t_load:.1f}s", flush=True)

    decay_p, nodecay_p = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or any(k in name for k in ("norm", "bias", "emb", "dw", "gamma", "freq_pos", "static_rot")):
            nodecay_p.append(param)
        else:
            decay_p.append(param)
    opt_g = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.8, 0.99), fused=(dev.type == "cuda"),
    )
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(0.8, 0.99), weight_decay=0.0, fused=(dev.type == "cuda"))

    mr_loss = MultiResSpectralLoss().to(dev)
    phase_loss = AntiWrappingPhaseLoss(512, 128).to(dev)
    curv_loss = YINAlignedHarmonicCurvatureLoss().to(dev)
    quiet_loss = QuietRegionLoss(512, 256).to(dev)

    sr = model.size_report()
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg["planner_cfg"] = p_cfg
    cfg["size_report"] = sr
    cfg["warmstart"] = ws_info
    cfg["stats"] = corpus.stats
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[v7-uni] total={sr['params']['total']:,} params, {sr['w8a8_mb']:.2f} MB W8A8 (planner {sr['planner_w8_mb']:.2f} MB)", flush=True)

    train_log = (args.out_dir / "train.jsonl").open("w")
    val_log = (args.out_dir / "val.jsonl").open("w")
    t0 = time.perf_counter()
    win_steps = 0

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

        idxs = rng.integers(0, len(train_items), size=args.batch_size)
        b_items = [train_items[int(i)] for i in idxs]
        batch = collate_unified_batch(b_items, fast_cache, dev)
        B, T_max = batch["phone_idx"].shape
        use_bf16 = dev.type == "cuda"

        # 1. Frozen planner h_phone + trunk prosody conditioning (with batched GPU predicted-prosody exposure!)
        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                ctx = model.planner.encode_context(
                    batch["phones"], batch["pclass"], batch["side_feats_22"],
                    batch["phone_mask"], batch["phone_lens"], batch["is_stress"], batch["is_sep"],
                )
            h_phone_det = ctx["h_phone"].detach()

            v_tr = batch["voiced_frame"].float() * batch["frame_mask"].float()
            f0_tr = batch["f0_st_frame"].float()
            rms_tr = batch["log_rms_frame"].float()

            # Smooth F0 jitter on clean GT trunk inputs
            if args.f0_jitter_st > 0.0:
                jit = make_smooth_f0_jitter(B, T_max, float(args.f0_jitter_st), dev)
                apply_j = torch.from_numpy(rng.random(B) < 0.50).to(dev)
                f0_tr = (f0_tr + jit * apply_j[:, None].float()).clamp(COMB_ST_MIN, COMB_ST_MAX) * v_tr

            # Batched GPU predicted-prosody trunk exposure (ramp 0 -> pred_exposure_prob over first 1500 steps)
            p_exp = float(args.pred_exposure_prob) * min(1.0, float(step) / 1500.0)
            if p_exp > 0.0:
                exp_indices = np.flatnonzero(rng.random(B) < p_exp)
                if len(exp_indices) > 0:
                    batch_predicted_prosody_exposure(
                        model.planner, h_phone_det, ctx["base_mean"], b_items, exp_indices,
                        fast_cache, v_tr, f0_tr, rms_tr, flow_steps=4, prosody_temp=0.85,
                    )

            f0_std_tr = ((f0_tr - float(model.local_f0_mean.item())) / max(float(model.local_f0_std.item()), 1e-4)) * v_tr
            rms_std_tr = ((rms_tr - float(model.local_rms_mean.item())) / max(float(model.local_rms_std.item()), 1e-4)) * batch["frame_mask"].float()
            pros_in = torch.stack([v_tr, f0_std_tr, rms_std_tr], dim=-1)

        # 2. Adapter + Unified Causal Trunk (L=1 lookahead)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            h_ac = model.adapter(h_phone_det, batch["phones"], batch["side_feats_22"], batch["phone_mask"])
            h_exp = torch.gather(h_ac, 1, batch["phone_idx"].unsqueeze(-1).expand(B, T_max, model.adapter.out_dim))
            frame_in = torch.cat([h_exp, pros_in.to(h_exp.dtype), batch["timing"].to(h_exp.dtype)], dim=-1)
            frame_in_cf = frame_in.transpose(1, 2).contiguous() * batch["frame_mask"][:, None, :].to(frame_in.dtype)
            if model.input_lookahead > 0:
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

        # 3. Waveform crops (O(1) precomputed prefix states + exact GT clean F0/voicing for oscillator!)
        n_crops = min(int(args.wave_crops), B)
        chosen_b = list(range(n_crops)) if n_crops == B else rng.choice(B, size=n_crops, replace=False).tolist()
        z_crops, f0_crops, v_crops, pcm_crops, seeds_b = [], [], [], [], []
        ph_arr = np.empty(n_crops, dtype=np.float64)
        pf_arr = np.empty(n_crops, dtype=np.float32)
        pv_arr = np.empty(n_crops, dtype=np.float32)
        st_arr = np.empty(n_crops, dtype=np.bool_)
        for ci, b in enumerate(chosen_b):
            u = b_items[b]
            fc = fast_cache[u.id]
            s0 = int(rng.integers(ctx_f, u.frames - crop_f + 1))
            left, right = s0 - ctx_f, s0 + crop_f
            ph_arr[ci] = fc["phase_arr"][left]
            pf_arr[ci] = fc["prev_f_arr"][left]
            pv_arr[ci] = fc["prev_v_arr"][left]
            st_arr[ci] = left > 0
            z_crops.append(z_full[b, :, left:right])
            f0_crops.append(torch.from_numpy(fc["f0_hz"][left:right]))
            v_crops.append(torch.from_numpy(fc["v_f32"][left:right]))
            seg = pcm_cache[u.id][s0 * HOP_LENGTH : right * HOP_LENGTH].astype(np.float32) / 32768.0
            pcm_crops.append(torch.from_numpy(seg))
            seeds_b.append(int(rng.integers(1, 1 << 31)))

        z_c = torch.stack(z_crops, dim=0)
        f0_c = torch.stack(f0_crops, dim=0).to(dev, non_blocking=True)
        v_c = torch.stack(v_crops, dim=0).to(dev, non_blocking=True)
        gt_pcm = torch.stack(pcm_crops, dim=0).to(dev, non_blocking=True)[:, None, :]
        src_st = SourceState(
            phase_f64=torch.from_numpy(ph_arr).to(dev, non_blocking=True),
            prev_f0_hz=torch.from_numpy(pf_arr).to(dev, non_blocking=True),
            prev_voiced=torch.from_numpy(pv_arr).to(dev, non_blocking=True),
            sample_index=0,
            started=torch.from_numpy(st_arr).to(dev, non_blocking=True),
        )

        core_off, core_len = ctx_f * HOP_LENGTH, crop_f * HOP_LENGTH
        use_gan = step >= args.gan_start
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            w_full = model.head(z_c, f0_c, v_c, seeds_b, src_state=src_st)
        w_pred = w_full[:, :, core_off : core_off + core_len].float()

        d_loss_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            aug = sample_pair_aug(n_crops, rng, dev)
            r_log, _ = disc_fn(gt_pcm * aug, use_bf16=use_bf16)
            f_log, _ = disc_fn(w_pred.detach() * aug, use_bf16=use_bf16)
            l_d = discriminator_hinge_loss(r_log, f_log)
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            d_loss_val = float(l_d.detach().item())

        opt_g.zero_grad(set_to_none=True)
        l_aux, _ = acoustic_mel_loss_v5(aux_mel, batch["mel_std"], batch["frame_mask"], voiced_frame=batch["voiced_frame"], raw_df_weight=0.25, raw_dt_voiced_weight=0.25)
        l_mel, l_lin, _, _ = mr_loss(w_pred, gt_pcm)
        l_ph = phase_loss(w_pred, gt_pcm)
        l_curv = curv_loss(w_pred, gt_pcm, f0_c[:, ctx_f:], v_c[:, ctx_f:] > 0.5)
        l_env = log_rms_envelope_loss(w_pred, gt_pcm, hop_len=64)
        l_quiet = quiet_loss(w_pred, gt_pcm)

        loss_g = (
            1.5 * l_aux
            + 45.0 * l_mel
            + 2.0 * l_lin
            + float(args.phase_weight) * l_ph
            + float(args.curv_weight) * l_curv
            + 2.0 * l_env
            + 2.0 * l_quiet
        )
        g_adv_val, fm_val = 0.0, 0.0
        if use_gan:
            ramp = min(1.0, (step - args.gan_start + 1) / float(max(1, args.gan_ramp)))
            aug_g = sample_pair_aug(n_crops, rng, dev)
            for param in disc.parameters():
                param.requires_grad_(False)
            with torch.no_grad():
                _, r_fmaps = disc_fn(gt_pcm * aug_g, use_bf16=use_bf16)
            f_log_g, f_fmaps = disc_fn(w_pred * aug_g, use_bf16=use_bf16)
            l_adv = generator_hinge_loss(f_log_g)
            l_fm = feature_matching_loss(r_fmaps, f_fmaps)
            loss_g = loss_g + ramp * (1.0 * l_adv + 2.0 * l_fm)
            g_adv_val, fm_val = float(l_adv.detach().item()), float(l_fm.detach().item())

        if not torch.isfinite(loss_g):
            raise RuntimeError(f"Nonfinite loss_g at step {step}")
        loss_g.backward()
        if use_gan:
            for param in disc.parameters():
                param.requires_grad_(True)
        gn = float(torch.nn.utils.clip_grad_norm_([param for param in model.parameters() if param.requires_grad], 2.0))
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
                step=step1, aux=float(l_aux.detach()), mel=float(l_mel.detach()), lin=float(l_lin.detach()),
                ph=float(l_ph.detach()), curv=float(l_curv.detach()), env=float(l_env.detach()),
                quiet=float(l_quiet.detach()), D=d_loss_val, G=g_adv_val, fm=fm_val, gn=gn, ms=ms,
            )
            train_log.write(json.dumps(row_log) + "\n")
            train_log.flush()
            print(
                f"[v7-uni] {step1:5d}/{args.steps} aux={row_log['aux']:.3f} mel={row_log['mel']:.4f} "
                f"lin={row_log['lin']:.3f} ph={row_log['ph']:.3f} curv={row_log['curv']:.3f} "
                f"D={d_loss_val:.3f} ms={ms:.1f} eta={eta:.1f}m",
                flush=True,
            )
            t0 = time.perf_counter()
            win_steps = 0

        if step1 % args.val_every == 0 or step1 == args.steps:
            val_items = corpus.continuity_items if args.full_train else corpus.cal_items
            val_split = "continuity" if args.full_train else "s2_cal"
            save_w = (args.out_dir / f"wavs_{val_split}") if step1 == args.steps else None
            ev = evaluate_v7_unified(ema.ema, val_items, rows, dev, save_wav_dir=save_w)
            ev["step"] = step1
            ev["split"] = val_split
            val_log.write(json.dumps(ev) + "\n")
            val_log.flush()
            m_sd = {k.replace(".inner.", "."): v for k, v in model.state_dict().items()}
            e_sd = {k.replace(".inner.", "."): v for k, v in ema.ema.state_dict().items()}
            torch.save(dict(step=step1, cfg=cfg, model=m_sd, ema=e_sd), args.out_dir / "latest.pt")
            print(
                f"  [VAL {val_split:10s} {step1:5d}] OF mr={ev['of_mr_mel']:.4f} reMel={ev['of_re_mel_l1']:.4f} "
                f"curv={ev['of_curv']:.4f} qt={ev['of_qt']}/{ev['e2e_qt']} OP_mr={ev['op_mr_mel']:.4f} "
                f"span={ev['e2e_span_ratio']:.3f} j25={ev['e2e_j25_pct']:.3f}% wj25={ev['wav_j25_pct']:.3f}% "
                f"pErr={ev['pitch_err_075_st']:.2f}/{ev['pitch_err_135_st']:.2f}st stream={ev['stream_max_err']:.1e}",
                flush=True,
            )

    m_sd = {k.replace(".inner.", "."): v for k, v in model.state_dict().items()}
    e_sd = {k.replace(".inner.", "."): v for k, v in ema.ema.state_dict().items()}
    torch.save(dict(step=args.steps, cfg=cfg, model=m_sd, ema=e_sd), args.out_dir / "final.pt")
    train_log.close()
    val_log.close()
    print(f"[v7-uni] COMPLETE -> {args.out_dir / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
