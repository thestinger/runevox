"""RuneVox v6 trainer for Rung 1 (waveform head bake-off on GT mels + real PCM) and Rung 2 (unified vs mel-bridge).

Strict scientific & holdout discipline:
- All Rung 1 & Rung 2 ablations train on the held-out pilot split (`full_train=False`) so `s2_cal`,
  `continuity`, and `s2_confirm` remain 100% unseen.
- Every training crop uses real left conv context (`ctx=16` frames) AND exact `float64` prefix
  oscillator phase accumulated from frame 0 to `left`, so crops never teach artificial boundary resets.
- Trains directly against recorded LJSpeech 1.1 PCM (Multi-Res STFT + APNet2 anti-wrapping phase +
  0-lag YIN harmonic curvature + hop-64 envelope + quiet-region penalty + MPD/MRD Hinge GAN & FM).
- Evaluates held-out `continuity` (re-extracted mel L1, MR-STFT, vcM, harmonic curvature, quiet 6-11 kHz,
  confirmed quiet tones `qt`, popping, AND formant-preserving pitch tracking at `0.75x` / `1.35x`!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import time
import wave

if __package__ != "research.runevox_v6":
    raise RuntimeError("Invoke via: ./research/runevox_v6/run.sh train ...")

import numpy as np
import torch
import torch.nn.functional as F

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.eval_pilot import _load_gt_full_and_prefix, measure_popping_metrics
from research.stage2_v3.features import (
    F0_REF_HZ,
    HOP_LENGTH,
    SAMPLE_RATE,
    extract_yin_f0_and_rms,
    unstandardize_for_v4,
)
from research.stage2_v3.train import configure_runtime
from research.stage2_v5.losses import YINAlignedHarmonicCurvatureLoss, log_rms_envelope_loss
from research.stage2_v5.model import ModelEMA
from research.vocos_v4.audit import audit_corpus
from research.vocos_v4.data import ROOT, SEAL, load_wav_pcm16
from research.vocos_v4.discriminators import VocosV4Discriminators
from research.vocos_v4.features import MEL_FLOOR, periodic_hann, slaney_mel_basis
from research.vocos_v4.losses import (
    MultiResSpectralLoss,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    sample_pair_aug,
)

from .losses import AntiWrappingPhaseLoss, QuietRegionLoss
from .model import MelBridgeVocoderV6
from .source import F0_MAX_HZ, F0_MIN_HZ, SourceState


def _prefix_source_state(
    f0_hz_full: np.ndarray,   # [T] float32
    voiced_full: np.ndarray,  # [T] float32
    left: int,
    device: torch.device,
) -> SourceState:
    """Compute exact `SourceState` at frame `left` in O(left) closed form (matching sample-by-sample f64 wrap)."""
    if left <= 0:
        return SourceState(
            phase_f64=torch.zeros((1,), dtype=torch.float64, device=device),
            prev_f0_hz=torch.full((1,), 180.0, dtype=torch.float32, device=device),
            prev_voiced=torch.zeros((1,), dtype=torch.float32, device=device),
            sample_index=0,
            started=torch.zeros((1,), dtype=torch.bool, device=device),
        )
    f0 = np.clip(f0_hz_full[:left].astype(np.float64), F0_MIN_HZ, F0_MAX_HZ)
    vf = np.clip(voiced_full[:left].astype(np.float64), 0.0, 1.0)
    two_pi = 2.0 * math.pi
    scale = two_pi / float(SAMPLE_RATE)
    phi = 0.0
    prev_f = float(f0[0])
    prev_v = 0.0
    for t in range(left):
        is_v = vf[t] >= 0.5
        was_v = prev_v >= 0.5
        cur_f = float(f0[t]) if is_v else prev_f
        f_start = cur_f if (is_v and not was_v) else prev_f
        # sum_{k=1}^{256} (f_start*(1-k/256) + cur_f*(k/256)) = 127.5*f_start + 128.5*cur_f
        phi = (phi + scale * (127.5 * f_start + 128.5 * cur_f)) % two_pi
        prev_f = cur_f
        prev_v = float(vf[t])
    return SourceState(
        phase_f64=torch.tensor([phi], dtype=torch.float64, device=device),
        prev_f0_hz=torch.tensor([float(prev_f)], dtype=torch.float32, device=device),
        prev_voiced=torch.tensor([float(prev_v)], dtype=torch.float32, device=device),
        sample_index=left * HOP_LENGTH,
        started=torch.ones((1,), dtype=torch.bool, device=device),
    )


def _collate_source_states(states: list[SourceState]) -> SourceState:
    # Note: sample_index varies per crop in batch; we pass per-item start via counter_noise_batch in training,
    # or align sample_index to 0 for crop noise (noise is stationary white noise -> crop offset is shift-invariant!).
    dev = states[0].phase_f64.device
    started_rows = [
        s.started.to(device=dev, dtype=torch.bool)
        if isinstance(s.started, torch.Tensor)
        else torch.full((s.phase_f64.shape[0],), bool(s.started), dtype=torch.bool, device=dev)
        for s in states
    ]
    return SourceState(
        phase_f64=torch.cat([s.phase_f64 for s in states], dim=0),
        prev_f0_hz=torch.cat([s.prev_f0_hz for s in states], dim=0),
        prev_voiced=torch.cat([s.prev_voiced for s in states], dim=0),
        sample_index=0,
        started=torch.cat(started_rows, dim=0),
    )


def _reextract_mel(wave_1d: torch.Tensor, win: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    w = wave_1d.float()
    pad = (1024 - 256) // 2
    wp = F.pad(w[None, None, :], (pad, pad), mode="reflect")[0, 0]
    sp = torch.stft(wp, 1024, hop_length=256, win_length=1024, window=win, center=False, return_complex=True)
    mag = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12)
    return torch.matmul(basis, mag).clamp_min(MEL_FLOOR).log()


@torch.inference_mode()
def evaluate_head_model(
    model: MelBridgeVocoderV6,
    items: list,
    rows_by_id: dict,
    device: torch.device,
    save_wav_dir: Path | None = None,
) -> dict:
    model.eval()
    mr_stft = MultiResSpectralLoss().to(device)
    win1024 = periodic_hann(1024, dtype=torch.float32).to(device)
    basis100 = slaney_mel_basis(n_fft=1024, n_mels=100).to(device)

    gt_waves, pred_waves, ref_v_masks = [], [], []
    mrs, lins, mel_l1s, vc_mids = [], [], [], []
    pitch_err_down, pitch_err_up, pitch_env_down, pitch_env_up = [], [], [], []

    if save_wav_dir is not None:
        save_wav_dir.mkdir(parents=True, exist_ok=True)

    for idx, u in enumerate(items):
        _, gt_pref = _load_gt_full_and_prefix(u.id, rows_by_id)
        gt_waves.append(gt_pref)
        vf = u.voiced_frame.astype(np.bool_)
        ref_v_masks.append(vf)

        m_raw = unstandardize_for_v4(torch.from_numpy(u.mel_std.astype(np.float32))[None].to(device))
        f0_hz = float(F0_REF_HZ) * torch.pow(2.0, torch.from_numpy(u.f0_st_frame.astype(np.float32))[None].to(device) / 12.0)
        v_t = torch.from_numpy(vf.astype(np.float32))[None].to(device)
        seed = [42 + idx]

        w_pred = model(m_raw, f0_hz, v_t, seed)[0, 0].cpu().numpy()[: len(gt_pref)]
        pred_waves.append(w_pred)

        gt_t = torch.from_numpy(gt_pref).to(device)
        pt = torch.from_numpy(w_pred).to(device)
        l_mr, l_lin, _, _ = mr_stft(pt[None, None], gt_t[None, None])
        m_gt = _reextract_mel(gt_t, win1024, basis100)
        m_pr = _reextract_mel(pt, win1024, basis100)
        t_min = min(m_gt.shape[-1], m_pr.shape[-1], len(vf))
        mrs.append(float(l_mr.item()))
        lins.append(float(l_lin.item()))
        mel_l1s.append(float((m_pr[:, :t_min] - m_gt[:, :t_min]).abs().mean().item()))
        vm = torch.from_numpy(vf[:t_min]).to(device)
        if vm.any():
            vc_mids.append(float((m_pr[37:70, :t_min] - m_pr[36:69, :t_min]).abs().mean(dim=0)[vm].mean().item()))

        # Formant-preserving pitch-shift probe on first 6 utterances (0.75x and 1.35x oscillator F0, unity trunk!)
        if idx < 6:
            for mult, err_list, env_list in ((0.75, pitch_err_down, pitch_env_down), (1.35, pitch_err_up, pitch_env_up)):
                f0_shift = (f0_hz * mult).clamp(F0_MIN_HZ, F0_MAX_HZ)
                w_sh = model(m_raw, f0_hz, v_t, seed, f0_hz_osc=f0_shift)[0, 0]
                v_y, f0_y_st, _ = extract_yin_f0_and_rms(w_sh, n_frames=len(w_sh) // HOP_LENGTH, device=device, repair=True)
                n_cmp = min(len(v_y), len(vf))
                both_v = vf[:n_cmp] & v_y[:n_cmp]
                if both_v.sum() >= 6:
                    target_st = 12.0 * np.log2(f0_shift[0, :n_cmp].cpu().numpy() / float(F0_REF_HZ))
                    err_st = float(np.median(np.abs(f0_y_st[:n_cmp][both_v] - target_st[both_v])))
                    err_list.append(err_st)
                # Coarse spectral-envelope preservation (mel bins 20..80 low-passed along frequency)
                m_sh = _reextract_mel(w_sh[: len(gt_pref)], win1024, basis100)
                tc = min(m_sh.shape[-1], m_pr.shape[-1], len(vf))
                if vf[:tc].any():
                    vm2 = torch.from_numpy(vf[:tc]).to(device)
                    env_pr = F.avg_pool1d(m_pr[:, :tc].transpose(0, 1).unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
                    env_sh = F.avg_pool1d(m_sh[:, :tc].transpose(0, 1).unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
                    env_list.append(float((env_sh[vm2, 15:80] - env_pr[vm2, 15:80]).abs().mean().item()))

        if save_wav_dir is not None:
            pcm16 = np.clip(w_pred * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(save_wav_dir / f"{idx:02d}_{u.id}_{model.head_name}.wav"), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(pcm16.tobytes())

    aud = audit_corpus(
        [(u.id, cw, gw) for u, cw, gw in zip(items, pred_waves, gt_waves, strict=True)],
        gt_unit_waves=gt_waves,
    )["summary"]
    pop = measure_popping_metrics(pred_waves, sample_rate=SAMPLE_RATE, device="cpu", ref_voiced_masks=ref_v_masks)
    return dict(
        head=model.head_name,
        params=model.param_count(),
        learned_macs=model.total_learned_macs_per_frame(),
        mr_mel=round(float(np.mean(mrs)), 4),
        lin_stft=round(float(np.mean(lins)), 4),
        re_mel_l1=round(float(np.mean(mel_l1s)), 4),
        vc_mid=round(float(np.mean(vc_mids)), 4),
        curv=round(float(aud["harmonic_curvature"]["mean_weighted_err"]), 4),
        q6_db=round(float(aud["fft_2048"]["quiet"]["mean_band_6_11k_delta_db"]), 2),
        qt=int(aud["local_100ms"]["confirmed_sustained_quiet_tones"]),
        pop_mod=round(float(pop["pop_mod_ratio"]), 4),
        pitch_err_075_st=round(float(np.mean(pitch_err_down)) if pitch_err_down else -1.0, 3),
        pitch_err_135_st=round(float(np.mean(pitch_err_up)) if pitch_err_up else -1.0, 3),
        pitch_env_075=round(float(np.mean(pitch_env_down)) if pitch_env_down else -1.0, 3),
        pitch_env_135=round(float(np.mean(pitch_env_up)) if pitch_env_up else -1.0, 3),
    )


def _lr_mult(step: int, total_steps: int, warmup: int, min_ratio: float = 0.10) -> float:
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def train_head_arm(args):
    configure_runtime()
    dev = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    out_dir = Path(args.out_dir)
    if (out_dir / "final.pt").exists() and not args.overwrite:
        raise FileExistsError(f"{out_dir / 'final.pt'} already exists (pass --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = Stage2V3Corpus(full_train=False, device=args.device, verify_wav_hashes=False)
    rows = [json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
    rows_by_id = {r["id"]: r for r in rows}

    # Filter train items long enough for crop + left context
    crop_f = int(args.crop_frames)
    ctx_f = 16
    min_frames = crop_f + ctx_f + 4
    train_items = [u for u in corpus.train_items if u.frames >= min_frames]
    print(f"[v6-head:{args.head}] train_items={len(train_items)} (full_train=False) crop={crop_f} ctx={ctx_f} bsz={args.batch_size}", flush=True)

    # Pre-cache int16 PCM in RAM (~1.1 GB total) so RTX 5090 is never disk-I/O starved
    t_load = time.perf_counter()
    pcm_cache: dict[str, np.ndarray] = {}
    for u in train_items:
        row = rows_by_id[u.id]
        pcm_cache[u.id] = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"])
    print(f"[v6-head:{args.head}] cached {len(pcm_cache)} PCM16 waves in RAM in {time.perf_counter()-t_load:.1f}s", flush=True)

    model = MelBridgeVocoderV6(args.head).to(dev)
    ema = ModelEMA(model, decay=args.ema_decay)
    disc = VocosV4Discriminators().to(dev)

    fused = dev.type == "cuda"
    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4, fused=fused)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.d_lr, betas=(0.8, 0.99), weight_decay=1e-4, fused=fused)

    mr_loss = MultiResSpectralLoss().to(dev)
    phase_loss = AntiWrappingPhaseLoss(512, 128).to(dev)
    curv_loss = YINAlignedHarmonicCurvatureLoss().to(dev)
    quiet_loss = QuietRegionLoss(512, 256).to(dev)

    cfg = vars(args).copy()
    cfg["out_dir"] = str(out_dir)
    cfg["params"] = model.param_count()
    cfg["learned_macs_per_frame"] = model.total_learned_macs_per_frame()
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[v6-head:{args.head}] params={cfg['params']:,} learned_macs={cfg['learned_macs_per_frame']/1e6:.2f}M/frame", flush=True)

    train_log = (out_dir / "train.jsonl").open("w")
    val_log = (out_dir / "val.jsonl").open("w")

    t0 = time.perf_counter()
    win_steps = 0
    total_f = crop_f + ctx_f

    for step in range(args.steps):
        model.train()
        disc.train()
        lr_mul = _lr_mult(step, args.steps, warmup=args.warmup, min_ratio=0.10)
        for pg in opt_g.param_groups:
            pg["lr"] = args.lr * lr_mul
        for pg in opt_d.param_groups:
            pg["lr"] = args.d_lr * lr_mul

        # Sample batch of crops with real left context + exact prefix f64 oscillator phase
        idxs = rng.integers(0, len(train_items), size=args.batch_size)
        mels_b, f0s_b, vs_b, pcms_b, states_b, seeds_b = [], [], [], [], [], []
        for idx in idxs:
            u = train_items[int(idx)]
            s0 = int(rng.integers(ctx_f, u.frames - crop_f + 1))
            left = s0 - ctx_f
            right = s0 + crop_f
            m_std = u.mel_std[:, left:right].astype(np.float32)
            f0_hz_all = float(F0_REF_HZ) * np.power(2.0, u.f0_st_frame.astype(np.float32) / 12.0)
            v_all = u.voiced_frame.astype(np.float32)

            states_b.append(_prefix_source_state(f0_hz_all, v_all, left, dev))
            mels_b.append(torch.from_numpy(m_std))
            f0s_b.append(torch.from_numpy(f0_hz_all[left:right]))
            vs_b.append(torch.from_numpy(v_all[left:right]))
            seg = pcm_cache[u.id][s0 * HOP_LENGTH : right * HOP_LENGTH].astype(np.float32) / 32768.0
            pcms_b.append(torch.from_numpy(seg))
            seeds_b.append(int(rng.integers(1, 1 << 31)))

        mel_raw = unstandardize_for_v4(torch.stack(mels_b, dim=0).to(dev, non_blocking=True))
        f0_hz = torch.stack(f0s_b, dim=0).to(dev, non_blocking=True)
        voiced = torch.stack(vs_b, dim=0).to(dev, non_blocking=True)
        gt_pcm = torch.stack(pcms_b, dim=0).to(dev, non_blocking=True)[:, None, :]  # [B, 1, crop_f*256]
        src_st = _collate_source_states(states_b)

        core_off = ctx_f * HOP_LENGTH
        core_len = crop_f * HOP_LENGTH
        use_gan = step >= args.gan_start

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            w_full = model(mel_raw, f0_hz, voiced, seeds_b, src_state=src_st)
        w_pred = w_full[:, :, core_off : core_off + core_len].float()

        # 1. Discriminator update
        d_loss_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            aug = sample_pair_aug(args.batch_size, rng, dev)
            r_log, _ = disc(gt_pcm * aug, use_bf16=True)
            f_log, _ = disc(w_pred.detach() * aug, use_bf16=True)
            l_d = discriminator_hinge_loss(r_log, f_log)
            l_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            d_loss_val = float(l_d.detach().item())

        # 2. Generator update
        opt_g.zero_grad(set_to_none=True)
        l_mel, l_lin, _, _ = mr_loss(w_pred, gt_pcm)
        l_ph = phase_loss(w_pred, gt_pcm)
        l_curv = curv_loss(w_pred, gt_pcm, f0_hz[:, ctx_f:], voiced[:, ctx_f:] > 0.5)
        l_env = log_rms_envelope_loss(w_pred, gt_pcm, hop_len=64)
        l_quiet = quiet_loss(w_pred, gt_pcm)

        loss_g = (
            45.0 * l_mel
            + 2.0 * l_lin
            + args.phase_weight * l_ph
            + args.curv_weight * l_curv
            + 2.0 * l_env
            + 2.0 * l_quiet
        )

        g_adv_val, fm_val = 0.0, 0.0
        if use_gan:
            ramp = min(1.0, (step - args.gan_start + 1) / float(max(1, args.gan_ramp)))
            aug_g = sample_pair_aug(args.batch_size, rng, dev)
            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                _, r_fmaps = disc(gt_pcm * aug_g, use_bf16=True)
            f_log_g, f_fmaps = disc(w_pred * aug_g, use_bf16=True)
            l_adv = generator_hinge_loss(f_log_g)
            l_fm = feature_matching_loss(r_fmaps, f_fmaps)
            loss_g = loss_g + ramp * (1.0 * l_adv + 2.0 * l_fm)
            g_adv_val = float(l_adv.detach().item())
            fm_val = float(l_fm.detach().item())

        if not torch.isfinite(loss_g):
            raise RuntimeError(f"Nonfinite loss_g at step {step}: mel={l_mel} lin={l_lin} ph={l_ph} curv={l_curv}")
        loss_g.backward()
        if use_gan:
            for p in disc.parameters():
                p.requires_grad_(True)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0))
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
                f"[{args.head:12s}] {step1:5d}/{args.steps} mel={row_log['mel']:.4f} lin={row_log['lin']:.3f} "
                f"ph={row_log['ph']:.3f} curv={row_log['curv']:.3f} qtL={row_log['quiet']:.3f} "
                f"D={d_loss_val:.3f} ms={ms:.1f} eta={eta:.1f}m",
                flush=True,
            )
            t0 = time.perf_counter()
            win_steps = 0

        if args.val_split != "none" and (step1 % args.val_every == 0 or step1 == args.steps):
            val_items = dict(
                s2_cal=corpus.cal_items,
                s2_confirm=corpus.confirm_items,
                continuity=corpus.continuity_items,
            )[args.val_split]
            save_w = (out_dir / f"wavs_{args.val_split}") if step1 == args.steps else None
            ev = evaluate_head_model(ema.ema, val_items, rows_by_id, dev, save_wav_dir=save_w)
            ev["step"] = step1
            ev["split"] = args.val_split
            val_log.write(json.dumps(ev) + "\n")
            val_log.flush()
            print(
                f"  [VAL {args.val_split} {step1:5d}] mr={ev['mr_mel']:.4f} lin={ev['lin_stft']:.4f} "
                f"reMel={ev['re_mel_l1']:.4f} vcM={ev['vc_mid']:.4f} curv={ev['curv']:.4f} "
                f"q6={ev['q6_db']:+.2f}dB qt={ev['qt']} pop={ev['pop_mod']:.4f} "
                f"pErr(0.75/1.35)={ev['pitch_err_075_st']:.2f}/{ev['pitch_err_135_st']:.2f}st",
                flush=True,
            )

    torch.save(dict(step=args.steps, cfg=cfg, model=model.state_dict(), ema=ema.ema.state_dict()), out_dir / "final.pt")
    if args.val_split != "none":
        (out_dir / f"eval_{args.val_split}.json").write_text(json.dumps(ev, indent=2))
    train_log.close()
    val_log.close()
    print(f"[v6-head:{args.head}] COMPLETE -> {out_dir / 'final.pt'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("head",), default="head")
    p.add_argument("--head", choices=("h512_subgain", "h512_v2_real", "h512_v2_complex", "h512_v3_real", "h512_v3_wide", "h512_hop128", "h256_4x", "slim_nsf_mrf"), required=True)
    p.add_argument("--val-split", choices=("s2_cal", "s2_confirm", "continuity", "none"), default="s2_cal")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--gan-start", type=int, default=3000)
    p.add_argument("--gan-ramp", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--crop-frames", type=int, default=64)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--d-lr", type=float, default=1.5e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--phase-weight", type=float, default=0.5)
    p.add_argument("--curv-weight", type=float, default=0.8)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=260601)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()
    train_head_arm(args)


if __name__ == "__main__":
    main()
