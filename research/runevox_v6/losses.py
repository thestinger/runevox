"""RuneVox v6 waveform losses: Multi-Res STFT, APNet2 anti-wrapping phase (Du et al., arXiv:2311.11545), 0-lag YIN curvature, hop-64 envelope, and quiet-region penalty."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from research.stage2_v5.losses import YINAlignedHarmonicCurvatureLoss, log_rms_envelope_loss
from research.vocos_v4.features import MEL_FLOOR, SAMPLE_RATE, periodic_hann
from research.vocos_v4.losses import (
    MultiResSpectralLoss,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    sample_pair_aug,
)


def _anti_wrap(x: torch.Tensor) -> torch.Tensor:
    """APNet2 anti-wrapping function `|x - 2*pi * round(x / (2*pi))|` in `[0, pi]`."""
    two_pi = 2.0 * math.pi
    return (x - two_pi * torch.round(x / two_pi)).abs()


class AntiWrappingPhaseLoss(nn.Module):
    """Exact time-shift & polarity invariant phase loss (2nd-order freq curvature + 1st-order time diff).

    Under an arbitrary utterance/oscillator time offset `tau` and polarity flip `pi`:
      phi_p(k, t) = phi_t(k, t) - (2*pi/N)*k*tau + pi
    - Absolute phase (`l_ip`) and 1st-order group delay (`phi[k+1] - phi[k]`) are UNOBSERVABLE because
      both depend on `tau`!
    - 2nd-order frequency curvature `phi[k+1] - 2*phi[k] + phi[k-1]` AND 1st-order time difference
      `phi[t+1] - phi[t]` cancel BOTH `tau` and `pi` identically!
    """

    def __init__(self, n_fft: int = 512, hop: int = 128):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            if p.shape[-1] < self.n_fft + self.hop:
                return p.sum() * 0.0
            sp = torch.stft(p, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
            with torch.no_grad():
                st = torch.stft(t, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
                mag_t = torch.sqrt(st.real.square() + st.imag.square() + 1e-12)
                phi_t = torch.atan2(st.imag, st.real + 1e-12)
                w = mag_t / mag_t.mean(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                w = w.clamp(0.0, 4.0)
            phi_p = torch.atan2(sp.imag, sp.real + 1e-12)
            # 2nd-order frequency curvature (100% invariant to BOTH global polarity AND sub-frame pulse time offset!)
            fc_p = phi_p[:, 2:, :] - 2.0 * phi_p[:, 1:-1, :] + phi_p[:, :-2, :]
            fc_t = phi_t[:, 2:, :] - 2.0 * phi_t[:, 1:-1, :] + phi_t[:, :-2, :]
            w_f = torch.minimum(torch.minimum(w[:, 2:, :], w[:, 1:-1, :]), w[:, :-2, :])
            l_fcurv = (_anti_wrap(fc_p - fc_t) * w_f).mean()
            # 1st-order phase time difference (instantaneous frequency — 100% invariant to polarity & start time!)
            ptd_p = phi_p[:, :, 1:] - phi_p[:, :, :-1]
            ptd_t = phi_t[:, :, 1:] - phi_t[:, :, :-1]
            w_t = torch.minimum(w[:, :, 1:], w[:, :, :-1])
            l_ptd = (_anti_wrap(ptd_p - ptd_t) * w_t).mean()
            return 0.5 * (l_fcurv + l_ptd)


class QuietRegionLoss(nn.Module):
    """Penalizes spurious predicted energy (especially 6–11 kHz) on quiet GT frames (`RMS < -50 dB`) to enforce `qt = 0/0`."""

    def __init__(self, n_fft: int = 512, hop: int = 256):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
        freqs = torch.linspace(0.0, 0.5 * SAMPLE_RATE, n_fft // 2 + 1)
        # Emphasize 6–11 kHz quiet-tone audit band (2x weight)
        fw = torch.where(freqs >= 6000.0, torch.full_like(freqs, 2.0), torch.ones_like(freqs))
        self.register_buffer("freq_w", fw[None, :, None], persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            if p.shape[-1] < self.n_fft:
                return p.sum() * 0.0
            with torch.no_grad():
                t_frames = t.unfold(-1, self.n_fft, self.hop)
                t_rms = torch.sqrt(t_frames.square().mean(dim=-1) + 1e-12)  # [B, N]
                quiet_mask = (t_rms < 3.16e-3).float()[:, None, :]  # < -50 dB
                if float(quiet_mask.sum().item()) < 1.0:
                    return p.sum() * 0.0
                st = torch.stft(t, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
                log_mt = torch.sqrt(st.real.square() + st.imag.square() + 1e-12).clamp_min(MEL_FLOOR).log()
            sp = torch.stft(p, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
            log_mp = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12).clamp_min(MEL_FLOOR).log()
            # One-sided overshoot penalty: strongly penalize predicted energy ABOVE GT in quiet regions
            overshoot = F.relu(log_mp - log_mt)
            num = (overshoot * self.freq_w * quiet_mask).sum()
            den = (self.freq_w * quiet_mask).sum().clamp_min(1.0)
            return num / den
