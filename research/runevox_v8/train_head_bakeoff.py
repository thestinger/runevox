"""Phase 3 2-arm native 44.1 kHz waveform head bakeoff (`H1024Knot289` vs `H1024Full513Slim`).

Runs a clean, matched ground-truth-mel + clean-F0 vocoder pilot on native 44.1 kHz HiFi-TTS speaker
`6097` (Phil Benson) with exact left-context f64 phase prefixing, bf16 autocast, EMA, 44.1 kHz MR-STFT,
4-band HF envelope loss, <=10 kHz APNet2 phase loss, quiet-region loss, and 44.1 kHz MPD+MRD+HF-MRD.
Exports held-out 44.1 kHz audition WAVs and per-band (0-11, 11-16, 16-20 kHz) log-spectral metrics.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import soundfile as sf
import torch
from torch import nn
import torch.nn.functional as F

from research.runevox_v6.model import CausalPointwiseMLP, CausalStepSpec
from research.runevox_v6.source import F0_MAX_HZ, F0_MIN_HZ
from research.stage2_v3.features import F0_REF_HZ
from research.stage2_v3.train import configure_runtime
from research.stage2_v5.model import ModelEMA
from research.vocos_v4.features import MEL_FLOOR, periodic_hann
from research.vocos_v4.losses import discriminator_hinge_loss, feature_matching_loss, generator_hinge_loss

from .heads44k import build_head_44k
from .losses44k import (
    CRITIC_WEIGHTS_44K,
    AntiWrappingPhaseLoss44k,
    Discriminators44k,
    HighBandEnvelopeLoss44k,
    MultiResSpectralLoss44k,
    QuietRegionLoss44k,
    slaney_mel_basis_44k,
)
from .source44k import (
    HOP_LENGTH_44K,
    SAMPLE_RATE_44K,
    SourceState44k,
    collate_source_states_44k,
    prefix_source_state_44k,
)


class MelBridgeVocoder44k(nn.Module):
    """Decoupled 128-mel -> 44.1 kHz waveform head bakeoff wrapper (identical 2-block causal bridge across arms)."""

    def __init__(self, head_name: str, mel_mean: np.ndarray, mel_std: np.ndarray, dim: int = 256, exp: int = 320):
        super().__init__()
        self.head_name = head_name
        self.dim = dim
        self.exp = exp
        self.register_buffer("mel_mean", torch.from_numpy(mel_mean.astype(np.float32))[None, :, None])
        self.register_buffer("mel_std", torch.from_numpy(mel_std.astype(np.float32))[None, :, None])
        self.in_proj = nn.Conv1d(128 + 2, dim, 1, bias=False)
        self.mlps = nn.ModuleList([CausalPointwiseMLP(dim, exp) for _ in range(2)])
        self.steps = nn.ModuleList([CausalStepSpec(dim, dilation=d, kernel_size=5, dropout=0.0) for d in (1, 2)])
        self.head = build_head_44k(head_name, in_dim=dim)

    def forward(
        self,
        mel_raw: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        src_state: SourceState44k | None = None,
    ) -> torch.Tensor:
        m_std = (mel_raw.float() - self.mel_mean) / self.mel_std
        f0_feat = torch.log(f0_hz.float().clamp(F0_MIN_HZ, F0_MAX_HZ) / 140.0)[:, None, :]
        v_feat = voiced.float().clamp(0.0, 1.0)[:, None, :]
        xin = torch.cat([m_std, f0_feat, v_feat], dim=1).to(self.in_proj.weight.dtype)
        x0 = self.in_proj(xin)
        x = x0
        for stp, mlp in zip(self.steps, self.mlps, strict=True):
            x, _ = stp(x, x0, mlp, None)
        return self.head(x, f0_hz, voiced, seeds, src_state=src_state)


@torch.inference_mode()
def evaluate_44k(
    model: MelBridgeVocoder44k,
    val_records: list[dict],
    device: torch.device,
    save_wav_dir: Path | None = None,
) -> dict:
    model.eval()
    mr_loss = MultiResSpectralLoss44k().to(device)
    hf_env = HighBandEnvelopeLoss44k().to(device)
    quiet_l = QuietRegionLoss44k().to(device)
    win1024 = periodic_hann(1024, dtype=torch.float32).to(device)
    win2048 = periodic_hann(2048, dtype=torch.float32).to(device)
    basis128 = slaney_mel_basis_44k(2048, 128).to(device)
    freqs = torch.linspace(0.0, 0.5 * SAMPLE_RATE_44K, 513, device=device)
    m_lf = freqs <= 11_025.0
    m_h1 = (freqs > 11_025.0) & (freqs <= 16_000.0)
    m_h2 = (freqs > 16_000.0) & (freqs <= 20_000.0)

    if save_wav_dir is not None:
        save_wav_dir.mkdir(parents=True, exist_ok=True)

    mel_l1s, mrs, lins, henvs, quiets = [], [], [], [], []
    lsd_lf, lsd_11_16, lsd_16_20 = [], [], []
    pad2048 = (2048 - HOP_LENGTH_44K) // 2

    for idx, r in enumerate(val_records[:40]):
        gt, sr = sf.read(r["wav_path"], dtype="float32")
        assert sr == SAMPLE_RATE_44K
        T = r["frames"]
        mel_raw = torch.from_numpy(r["mel128"].astype(np.float32))[None].to(device)
        f0_hz = float(F0_REF_HZ) * torch.pow(2.0, torch.from_numpy(r["f0_st"].astype(np.float32))[None].to(device) / 12.0)
        v_t = torch.from_numpy(r["voiced"].astype(np.float32))[None].to(device)
        pred = model(mel_raw, f0_hz, v_t, [100 + idx])[0, 0].float()
        gt_t = torch.from_numpy(gt[: pred.numel()]).to(device)
        pred = pred[: gt_t.numel()]

        lm, ll = mr_loss(pred[None, None], gt_t[None, None])
        mrs.append(float(lm.item()))
        lins.append(float(ll.item()))
        henvs.append(float(hf_env(pred[None, None], gt_t[None, None]).item()))
        quiets.append(float(quiet_l(pred[None, None], gt_t[None, None]).item()))

        # Full-band 128-mel L1
        sp_g = torch.stft(F.pad(gt_t[None, None], (pad2048, pad2048), mode="reflect")[0, 0], 2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True)
        sp_p = torch.stft(F.pad(pred[None, None], (pad2048, pad2048), mode="reflect")[0, 0], 2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True)
        mg = torch.matmul(basis128, sp_g.abs()).clamp_min(MEL_FLOOR).log()
        mp = torch.matmul(basis128, sp_p.abs()).clamp_min(MEL_FLOOR).log()
        mel_l1s.append(float((mp - mg).abs().mean().item()))

        # Per-band log-spectral distance (dB) on 1024/256 STFT
        s_g = torch.stft(gt_t, 1024, 256, 1024, win1024, center=True, return_complex=True).abs().clamp_min(1e-5)
        s_p = torch.stft(pred, 1024, 256, 1024, win1024, center=True, return_complex=True).abs().clamp_min(1e-5)
        db_diff_sq = (20.0 * (torch.log10(s_p) - torch.log10(s_g))).square()
        lsd_lf.append(float(db_diff_sq[m_lf].mean().sqrt().item()))
        lsd_11_16.append(float(db_diff_sq[m_h1].mean().sqrt().item()))
        lsd_16_20.append(float(db_diff_sq[m_h2].mean().sqrt().item()))

        if save_wav_dir is not None and idx < 6:
            sf.write(str(save_wav_dir / f"{r['id']}_gt.wav"), gt_t.cpu().numpy(), SAMPLE_RATE_44K, subtype="PCM_16")
            sf.write(str(save_wav_dir / f"{r['id']}_{model.head_name}.wav"), pred.clamp(-0.99, 0.99).cpu().numpy(), SAMPLE_RATE_44K, subtype="PCM_16")

    return dict(
        mel128_l1=round(float(np.mean(mel_l1s)), 4),
        mr_mel=round(float(np.mean(mrs)), 4),
        mr_lin=round(float(np.mean(lins)), 4),
        hf_env=round(float(np.mean(henvs)), 4),
        quiet_6_22=round(float(np.mean(quiets)), 4),
        lsd_0_11_db=round(float(np.mean(lsd_lf)), 3),
        lsd_11_16_db=round(float(np.mean(lsd_11_16)), 3),
        lsd_16_20_db=round(float(np.mean(lsd_16_20)), 3),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", type=str, required=True, choices=("h1024_knot289", "h1024_full513_slim"))
    ap.add_argument("--cache", type=Path, default=Path("/scratch/runevox/datasets/hifi_tts/spk_6097/cache_44k.pt"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop-frames", type=int, default=64)  # ~0.74s target + 16 left ctx = 80 frames (~0.93s)
    ap.add_argument("--ctx-frames", type=int, default=16)
    ap.add_argument("--gan-start", type=int, default=4_000)
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    configure_runtime()
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    blob = torch.load(args.cache, map_location="cpu", weights_only=False)
    mel_mean, mel_std = blob["mel_mean"], blob["mel_std"]
    records = blob["records"]
    train_recs = [r for r in records if r["split"] == "train" and r["frames"] >= args.crop_frames + args.ctx_frames + 4]
    val_recs = [r for r in records if r["split"] != "train"]
    print(f"[{args.head}] loaded train={len(train_recs)}, val={len(val_recs)} from {args.cache}", flush=True)

    # Preload WAVs into RAM (30h of 44.1 kHz PCM16 ~ 9.5 GB? Actually read on demand cleanly via soundfile!)
    model = MelBridgeVocoder44k(args.head, mel_mean, mel_std).to(device)
    ema = ModelEMA(model, decay=0.999)
    disc = Discriminators44k().to(device)
    mr_loss = MultiResSpectralLoss44k().to(device)
    hf_env = HighBandEnvelopeLoss44k().to(device)
    phase_l = AntiWrappingPhaseLoss44k(1024, 256, max_hz=10_000.0).to(device)
    quiet_l = QuietRegionLoss44k(1024, 512).to(device)

    n_head_params = sum(p.numel() for p in model.head.parameters())
    macs_m = model.head.learned_macs_per_frame() / 1e6
    print(f"[{args.head}] head_params={n_head_params:,} | head_MACs/frame={macs_m:.2f}M", flush=True)

    opt_g = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=2e-5)

    total_frames = args.ctx_frames + args.crop_frames
    ctx_samp = args.ctx_frames * HOP_LENGTH_44K
    t_start = time.time()
    best_mel = 1e9
    log_rows = []

    for step in range(1, args.steps + 1):
        model.train()
        disc.train()
        batch_recs = random.choices(train_recs, k=args.batch_size)
        mels, f0s, vs, wavs, states, seeds = [], [], [], [], [], []
        for r in batch_recs:
            T = r["frames"]
            # Sample left so crop fits cleanly inside [0, T - total_frames]
            left = random.randint(0, T - total_frames)
            right = left + total_frames
            wav_seg, _ = sf.read(
                r["wav_path"],
                start=left * HOP_LENGTH_44K,
                frames=total_frames * HOP_LENGTH_44K,
                dtype="float32",
            )
            f0_full_hz = float(F0_REF_HZ) * np.power(2.0, r["f0_st"].astype(np.float32) / 12.0)
            v_full = r["voiced"].astype(np.float32)
            st = prefix_source_state_44k(f0_full_hz, v_full, left, device)
            mels.append(torch.from_numpy(r["mel128"][:, left:right].astype(np.float32)))
            f0s.append(torch.from_numpy(f0_full_hz[left:right]))
            vs.append(torch.from_numpy(v_full[left:right]))
            wavs.append(torch.from_numpy(wav_seg))
            states.append(st)
            seeds.append(random.randint(1, 2**31 - 1))

        mel_b = torch.stack(mels, dim=0).to(device, non_blocking=True)
        f0_b = torch.stack(f0s, dim=0).to(device, non_blocking=True)
        v_b = torch.stack(vs, dim=0).to(device, non_blocking=True)
        gt_b = torch.stack(wavs, dim=0).unsqueeze(1).to(device, non_blocking=True)
        st_b = collate_source_states_44k(states)

        use_gan = step >= args.gan_start
        gan_ramp = min(1.0, (step - args.gan_start) / 2000.0) if use_gan else 0.0

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_full = model(mel_b, f0_b, v_b, seeds, src_state=st_b)
        pred_crop = pred_full[:, :, ctx_samp:]
        gt_crop = gt_b[:, :, ctx_samp:]

        # Discriminator step
        d_loss_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                r_outs, f_outs, _, _ = disc(gt_crop, pred_crop.detach())
                d_loss = discriminator_hinge_loss(r_outs, f_outs, critic_weights=CRITIC_WEIGHTS_44K)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
            opt_d.step()
            d_loss_val = float(d_loss.item())

        # Generator step
        opt_g.zero_grad(set_to_none=True)
        l_mel, l_lin = mr_loss(pred_crop, gt_crop)
        l_hf = hf_env(pred_crop, gt_crop)
        l_ph = phase_l(pred_crop, gt_crop)
        l_qt = quiet_l(pred_crop, gt_crop)
        g_loss = 45.0 * l_mel + 2.0 * l_lin + 2.5 * l_hf + 1.0 * l_ph + 2.0 * l_qt

        g_adv_val, g_fm_val = 0.0, 0.0
        if use_gan:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, f_outs_g, r_feats_g, f_feats_g = disc(gt_crop, pred_crop)
                l_adv = generator_hinge_loss(f_outs_g, critic_weights=CRITIC_WEIGHTS_44K)
                l_fm = feature_matching_loss(r_feats_g, f_feats_g, critic_weights=CRITIC_WEIGHTS_44K)
            g_loss = g_loss + gan_ramp * (1.0 * l_adv + 2.0 * l_fm)
            g_adv_val = float(l_adv.item())
            g_fm_val = float(l_fm.item())

        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt_g.step()
        ema.update(model)
        sched_g.step()
        if use_gan:
            sched_d.step()

        if step % 500 == 0 or step == 1:
            sps = step / max(time.time() - t_start, 1e-3)
            print(
                f"[{args.head}] step={step:5d}/{args.steps} ({sps:.1f} it/s) | "
                f"mel={l_mel.item():.3f} lin={l_lin.item():.3f} hf={l_hf.item():.3f} "
                f"ph={l_ph.item():.3f} qt={l_qt.item():.3f} d={d_loss_val:.3f} adv={g_adv_val:.3f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            wav_dir = (args.out_dir / f"wavs_step{step}") if step == args.steps else None
            metrics = evaluate_44k(ema.ema, val_recs, device, save_wav_dir=wav_dir)
            metrics["step"] = step
            metrics["elapsed_s"] = round(time.time() - t_start, 1)
            log_rows.append(metrics)
            print(f"[{args.head} EVAL @ {step}] {json.dumps(metrics)}", flush=True)
            if metrics["mel128_l1"] < best_mel:
                best_mel = metrics["mel128_l1"]
                torch.save(
                    dict(
                        head=args.head,
                        step=step,
                        model=model.state_dict(),
                        ema=ema.ema.state_dict(),
                        metrics=metrics,
                        mel_mean=mel_mean,
                        mel_std=mel_std,
                    ),
                    args.out_dir / "best.pt",
                )
            (args.out_dir / "eval_log.json").write_text(json.dumps(log_rows, indent=2) + "\n")

    print(f"[{args.head}] FINISHED in {(time.time()-t_start)/60:.1f} min | best_mel128_l1={best_mel:.4f}", flush=True)


if __name__ == "__main__":
    main()
