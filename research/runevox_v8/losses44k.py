"""Native 44.1 kHz waveform losses and discriminators for RuneVox Phase 3.

Tailored for 44,100 Hz speech:
- Full-band MR-STFT (`512/128, 1024/256, 2048/512, 4096/1024` with 64/80/100/128 Slaney mels to 22.05 kHz).
- Explicit 4-band HF envelope supervision (`11-14, 14-17, 17-20, 20-22.05 kHz`) + quiet overshoot penalty.
- Anti-wrapping phase loss gated strictly below `10 kHz` so stochastic HF noise phase adds zero variance.
- Quiet-region overshoot loss (`1024/512`) with 2x weight on `6-22.05 kHz`.
- Native 44.1 kHz discriminators: MPD `(1,2,3,5,7,11)` + MRD `(1024/256, 2048/512, 4096/1024)` +
  dedicated short-window `512/128` (`11.6 ms`) high-band MRD cropped to `9-22.05 kHz` for crisp `/s, ʃ, t, k/`.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from research.vocos_v4.discriminators import PeriodDiscriminator
from research.vocos_v4.features import MEL_FLOOR, periodic_hann

from .source44k import SAMPLE_RATE_44K


def slaney_mel_basis_44k(
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float = 22_050.0,
    sr: int = SAMPLE_RATE_44K,
) -> torch.Tensor:
    """Slaney-normalized mel filterbank `[n_mels, n_fft//2 + 1]` at 44.1 kHz."""
    def hz_to_mel(f: torch.Tensor) -> torch.Tensor:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return torch.where(f >= min_log_hz, min_log_mel + torch.log(f.clamp_min(1e-6) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m: torch.Tensor) -> torch.Tensor:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return torch.where(m >= min_log_mel, min_log_hz * torch.exp(logstep * (m - min_log_mel)), m * f_sp)

    m_min = hz_to_mel(torch.tensor(fmin, dtype=torch.float64))
    m_max = hz_to_mel(torch.tensor(fmax, dtype=torch.float64))
    m_pts = torch.linspace(float(m_min), float(m_max), n_mels + 2, dtype=torch.float64)
    hz_pts = mel_to_hz(m_pts)
    fft_freqs = torch.linspace(0.0, 0.5 * sr, n_fft // 2 + 1, dtype=torch.float64)
    fb = torch.zeros((n_mels, n_fft // 2 + 1), dtype=torch.float64)
    for i in range(n_mels):
        f_l, f_c, f_r = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        lower = (fft_freqs - f_l) / (f_c - f_l).clamp_min(1e-9)
        upper = (f_r - fft_freqs) / (f_r - f_c).clamp_min(1e-9)
        w = torch.clamp(torch.minimum(lower, upper), min=0.0)
        enorm = 2.0 / (f_r - f_l).clamp_min(1e-9)
        fb[i] = w * enorm
    return fb.to(torch.float32)


class MultiResSpectralLoss44k(nn.Module):
    """4-resolution 44.1 kHz Slaney log-mel L1 + smooth-weighted linear log-mag & spectral convergence."""

    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int], ...] = (
            (512, 128, 64),
            (1024, 256, 80),
            (2048, 512, 100),
            (4096, 1024, 128),
        ),
    ):
        super().__init__()
        self.resolutions = resolutions
        for i, (n_fft, _, n_mels) in enumerate(resolutions):
            self.register_buffer(f"win_{i}", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
            self.register_buffer(f"mel_{i}", slaney_mel_basis_44k(n_fft, n_mels), persistent=False)
            freqs = torch.linspace(0.0, 0.5 * SAMPLE_RATE_44K, n_fft // 2 + 1)
            # Smooth perceptual HF shelf: 1.0 <= 8 kHz, ramps to 1.5 at 16 kHz, tapers to 0.6 at 22.05 kHz
            fw = torch.ones_like(freqs)
            m_mid = (freqs > 8000.0) & (freqs <= 16000.0)
            m_hi = freqs > 16000.0
            fw[m_mid] = 1.0 + 0.5 * (freqs[m_mid] - 8000.0) / 8000.0
            fw[m_hi] = 1.5 - 0.9 * (freqs[m_hi] - 16000.0) / 6050.0
            self.register_buffer(f"fw_{i}", fw[None, :, None], persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            mel_l1 = p.sum() * 0.0
            lin_loss = p.sum() * 0.0
            used = 0
            for i, (n_fft, hop, _) in enumerate(self.resolutions):
                if p.shape[-1] < n_fft:
                    continue
                win = getattr(self, f"win_{i}")
                mel_b = getattr(self, f"mel_{i}")
                fw = getattr(self, f"fw_{i}")
                sp = torch.stft(p, n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
                with torch.no_grad():
                    st = torch.stft(t, n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
                    mag_t = torch.sqrt(st.real.square() + st.imag.square() + 1e-12)
                    mel_t = torch.matmul(mel_b, mag_t).clamp_min(MEL_FLOOR).log()
                    log_t = mag_t.clamp_min(MEL_FLOOR).log()
                mag_p = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12)
                mel_p = torch.matmul(mel_b, mag_p).clamp_min(MEL_FLOOR).log()
                log_p = mag_p.clamp_min(MEL_FLOOR).log()
                mel_l1 = mel_l1 + (mel_p - mel_t).abs().mean()
                l_log = ((log_p - log_t).abs() * fw).mean()
                l_sc = torch.linalg.norm(mag_p - mag_t, dim=(1, 2)) / torch.linalg.norm(mag_t, dim=(1, 2)).clamp_min(1e-5)
                lin_loss = lin_loss + l_log + 0.5 * l_sc.mean()
                used += 1
            inv = 1.0 / max(used, 1)
            return mel_l1 * inv, lin_loss * inv


class HighBandEnvelopeLoss44k(nn.Module):
    """4-band HF log-RMS envelope supervision (`11-14, 14-17, 17-20, 20-22.05 kHz`) + quiet excess-energy penalty."""

    BANDS_HZ = ((11_000.0, 14_000.0), (14_000.0, 17_000.0), (17_000.0, 20_000.0), (20_000.0, 22_050.0))

    def __init__(self, n_fft: int = 1024, hop: int = 256):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(SAMPLE_RATE_44K))
        masks = []
        for lo, hi in self.BANDS_HZ:
            m = ((freqs >= lo) & (freqs <= hi)).float()
            masks.append(m / m.sum().clamp_min(1.0))
        self.register_buffer("band_mat", torch.stack(masks, dim=0), persistent=False)  # [4, 513]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            if p.shape[-1] < self.n_fft:
                return p.sum() * 0.0
            sp = torch.stft(p, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
            with torch.no_grad():
                st = torch.stft(t, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
                pwr_t = st.real.square() + st.imag.square()
                eb_t = torch.matmul(self.band_mat, pwr_t).clamp_min(1e-10).sqrt().log()  # [B, 4, S]
                quiet = (eb_t < math.log(1e-4)).float()
            pwr_p = sp.real.square() + sp.imag.square()
            eb_p = torch.matmul(self.band_mat, pwr_p).clamp_min(1e-10).sqrt().log()
            l_env = (eb_p - eb_t).abs().mean()
            l_quiet = (F.relu(eb_p - eb_t) * quiet).sum() / quiet.sum().clamp_min(1.0)
            return l_env + 0.5 * l_quiet


class AntiWrappingPhaseLoss44k(nn.Module):
    """APNet2 shift/polarity-invariant phase curvature & time-diff loss gated strictly below `max_hz` (10 kHz)."""

    def __init__(self, n_fft: int = 1024, hop: int = 256, max_hz: float = 10_000.0):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.max_bin = int(round(max_hz / (SAMPLE_RATE_44K / float(n_fft)))) + 1
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)

    @staticmethod
    def _anti_wrap(x: torch.Tensor) -> torch.Tensor:
        two_pi = 2.0 * math.pi
        return (x - two_pi * torch.round(x / two_pi)).abs()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            if p.shape[-1] < self.n_fft + self.hop:
                return p.sum() * 0.0
            sp = torch.stft(p, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)[:, : self.max_bin]
            with torch.no_grad():
                st = torch.stft(t, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)[:, : self.max_bin]
                mag_t = torch.sqrt(st.real.square() + st.imag.square() + 1e-12)
                phi_t = torch.atan2(st.imag, st.real + 1e-12)
                w = (mag_t / mag_t.mean(dim=(1, 2), keepdim=True).clamp_min(1e-5)).clamp(0.0, 4.0)
            phi_p = torch.atan2(sp.imag, sp.real + 1e-12)
            fc_p = phi_p[:, 2:, :] - 2.0 * phi_p[:, 1:-1, :] + phi_p[:, :-2, :]
            fc_t = phi_t[:, 2:, :] - 2.0 * phi_t[:, 1:-1, :] + phi_t[:, :-2, :]
            w_f = torch.minimum(torch.minimum(w[:, 2:, :], w[:, 1:-1, :]), w[:, :-2, :])
            l_fcurv = (self._anti_wrap(fc_p - fc_t) * w_f).mean()
            ptd_p = phi_p[:, :, 1:] - phi_p[:, :, :-1]
            ptd_t = phi_t[:, :, 1:] - phi_t[:, :, :-1]
            w_t = torch.minimum(w[:, :, 1:], w[:, :, :-1])
            l_ptd = (self._anti_wrap(ptd_p - ptd_t) * w_t).mean()
            return 0.5 * (l_fcurv + l_ptd)


class QuietRegionLoss44k(nn.Module):
    """Penalizes predicted spectral energy above GT on quiet 44.1 kHz frames (`RMS < -50 dB`), 2x on `6-22 kHz`."""

    def __init__(self, n_fft: int = 1024, hop: int = 512):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(SAMPLE_RATE_44K))
        fw = torch.where(freqs >= 6000.0, torch.full_like(freqs, 2.0), torch.ones_like(freqs))
        self.register_buffer("freq_w", fw[None, :, None], persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            if p.shape[-1] < self.n_fft:
                return p.sum() * 0.0
            with torch.no_grad():
                t_rms = torch.sqrt(t.unfold(-1, self.n_fft, self.hop).square().mean(dim=-1) + 1e-12)
                quiet_mask = (t_rms < 3.16e-3).float()[:, None, :]
                if float(quiet_mask.sum().item()) < 1.0:
                    return p.sum() * 0.0
                st = torch.stft(t, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
                log_mt = torch.sqrt(st.real.square() + st.imag.square() + 1e-12).clamp_min(MEL_FLOOR).log()
            sp = torch.stft(p, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
            log_mp = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12).clamp_min(MEL_FLOOR).log()
            overshoot = F.relu(log_mp - log_mt)
            return (overshoot * self.freq_w * quiet_mask).sum() / (self.freq_w * quiet_mask).sum().clamp_min(1.0)


class CrispnessLoss44k(nn.Module):
    """Anti-muffling 6-band spectral-balance + HF temporal-attack/flux loss for 44.1 kHz voice enrollment.

    Directly counters L1 conditional-median smoothing by matching:
    1. Active-speech mean log-power across `[0-1k, 1-4k, 4-8k, 8-12k, 12-16k, 16-22.05k]` Hz
       (with 1.5x emphasis on `1-22 kHz` presence/clarity/air).
    2. Frame-to-frame temporal envelope differences (`diff`) and modulation depth (`std(diff)`)
       in `1-22 kHz` so consonant attacks stay sharp rather than smeared.
    3. High-band (`4-16 kHz`) fine spectral flux so fricative and upper-harmonic crispness is preserved.
    """

    BANDS_HZ = (
        (0.0, 1_000.0),
        (1_000.0, 4_000.0),
        (4_000.0, 8_000.0),
        (8_000.0, 12_000.0),
        (12_000.0, 16_000.0),
        (16_000.0, 22_050.0),
    )

    def __init__(self, n_fft: int = 1024, hop: int = 256):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(SAMPLE_RATE_44K))
        masks = []
        for lo, hi in self.BANDS_HZ:
            m = ((freqs >= lo) & (freqs <= hi)).float()
            masks.append(m / m.sum().clamp_min(1.0))
        self.register_buffer("band_mat", torch.stack(masks, dim=0), persistent=False)  # [6, 513]
        self.register_buffer("band_w", torch.tensor([1.0, 1.5, 1.5, 1.5, 1.5, 1.2], dtype=torch.float32), persistent=False)
        self.register_buffer("hf_flux_mask", ((freqs >= 4_000.0) & (freqs <= 16_000.0)).float()[None, :, None], persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            if p.shape[-1] < self.n_fft + self.hop:
                return p.sum() * 0.0
            sp = torch.stft(p, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
            with torch.no_grad():
                st = torch.stft(t, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=False, return_complex=True)
                pwr_t = st.real.square() + st.imag.square()
                eb_t = 0.5 * torch.matmul(self.band_mat, pwr_t).clamp_min(1e-10).log()  # [B, 6, S]
                # Exact Parseval-normalized frame mean-square energy (even & odd n_fft, -40 dBFS RMS gate)
                win_sq_sum = self.window.square().sum().clamp_min(1.0)
                nyq_w = 1.0 if (self.n_fft % 2 == 0) else 2.0
                frame_rms_sq = (
                    pwr_t[:, 0, :] + nyq_w * pwr_t[:, -1, :] + 2.0 * pwr_t[:, 1:-1, :].sum(dim=1)
                ) / (float(self.n_fft) * win_sq_sum)  # [B, S]
                active = (frame_rms_sq > 1e-4).float()  # [B, S] (RMS > 0.01 / -40 dBFS)
                active_cnt = active.sum()
                if float(active_cnt.item()) < 1.0:
                    return p.sum() * 0.0
                active_sum = active_cnt.clamp_min(1.0)
                active_d = active[:, 1:] * active[:, :-1]  # [B, S-1]
                active_d_cnt = active_d.sum()
                active_d_sum = active_d_cnt.clamp_min(1.0)
                log_mt = torch.sqrt(pwr_t + 1e-12).clamp_min(MEL_FLOOR).log()
                flux_t = ((log_mt[:, :, 1:] - log_mt[:, :, :-1]).abs() * self.hf_flux_mask * active_d[:, None, :]).sum() / (
                    self.hf_flux_mask.sum() * active_d_sum
                ).clamp_min(1.0)
                deb_t = eb_t[:, 1:, 1:] - eb_t[:, 1:, :-1]  # [B, 5, S-1] (1-22 kHz)
                mod_t = torch.sqrt((deb_t.square() * active_d[:, None, :]).sum(dim=(0, 2)) / active_d_sum + 1e-8)

            pwr_p = sp.real.square() + sp.imag.square()
            eb_p = 0.5 * torch.matmul(self.band_mat, pwr_p).clamp_min(1e-10).log()  # [B, 6, S]
            # 1. Batch-level active speech band balance (prevents -2..-8 dB HF rolloff!)
            mean_p = (eb_p * active[:, None, :]).sum(dim=(0, 2)) / active_sum
            mean_t = (eb_t * active[:, None, :]).sum(dim=(0, 2)) / active_sum
            l_bal = ((mean_p - mean_t).abs() * self.band_w).mean()

            # 2. Temporal envelope sharpness + under-modulation penalty in 1-22 kHz
            deb_p = eb_p[:, 1:, 1:] - eb_p[:, 1:, :-1]
            l_dt = ((deb_p - deb_t).abs() * active_d[:, None, :]).sum() / (5.0 * active_d_sum)
            mod_p = torch.sqrt((deb_p.square() * active_d[:, None, :]).sum(dim=(0, 2)) / active_d_sum + 1e-8)
            l_mod = (F.relu(mod_t - mod_p) + 0.25 * (mod_p - mod_t).abs()).mean()

            # 3. Fine HF spectral flux (4-16 kHz)
            log_mp = torch.sqrt(pwr_p + 1e-12).clamp_min(MEL_FLOOR).log()
            flux_p = ((log_mp[:, :, 1:] - log_mp[:, :, :-1]).abs() * self.hf_flux_mask * active_d[:, None, :]).sum() / (
                self.hf_flux_mask.sum() * active_d_sum
            ).clamp_min(1.0)
            l_flux = F.relu(flux_t - flux_p) + 0.25 * (flux_p - flux_t).abs()

            return l_bal + 0.5 * l_dt + 1.0 * l_mod + 1.5 * l_flux


class ComplexBandMRD(nn.Module):
    """Complex + log-mag STFT discriminator (optionally cropped to a frequency band, e.g. `9-22.05 kHz`)."""

    def __init__(self, n_fft: int, hop: int, fmin_hz: float = 0.0, channels: int = 32):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.min_bin = int(round(fmin_hz / (SAMPLE_RATE_44K / float(n_fft)))) if fmin_hz > 0.0 else 0
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(3, channels, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
            ]
        )
        self.post = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        with torch.autocast(wav.device.type, enabled=False):
            x = wav[:, 0].float() if wav.ndim == 3 else wav.float()
            spec = torch.stft(x, self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, center=True, return_complex=True)
            if self.min_bin > 0:
                spec = spec[:, self.min_bin :, :]
            mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-12)
            # [B, 3, T, F]
            h = torch.stack([spec.real, spec.imag, mag.clamp_min(MEL_FLOOR).log()], dim=1).transpose(2, 3)
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            feats.append(h)
        out = self.post(h)
        feats.append(out)
        return out.flatten(1, -1), feats


CRITIC_WEIGHTS_44K = tuple([5.0 / 6.0] * 6 + [0.5] * 4)


class Discriminators44k(nn.Module):
    """Native 44.1 kHz MPD + full-band MRD + short-window 9-22 kHz HF transient MRD."""

    def __init__(self):
        super().__init__()
        self.mpds = nn.ModuleList([PeriodDiscriminator(p) for p in (1, 2, 3, 5, 7, 11)])
        self.mrds = nn.ModuleList(
            [
                ComplexBandMRD(512, 128, fmin_hz=9_000.0, channels=32),  # 11.6 ms HF transient critic!
                ComplexBandMRD(1024, 256, fmin_hz=0.0, channels=32),
                ComplexBandMRD(2048, 512, fmin_hz=0.0, channels=32),
                ComplexBandMRD(4096, 1024, fmin_hz=0.0, channels=32),
            ]
        )

    def forward_single(self, wav: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        outs, feats = [], []
        for d in (*self.mpds, *self.mrds):
            o, f = d(wav)
            outs.append(o)
            feats.append(f)
        return outs, feats

    def forward(
        self, real: torch.Tensor, fake: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        r_outs, r_feats = self.forward_single(real)
        f_outs, f_feats = self.forward_single(fake)
        return r_outs, f_outs, r_feats, f_feats


def log_rms_envelope_loss_44k(
    wav_pred: torch.Tensor,
    wav_ref: torch.Tensor,
    win_len: int = 512,
    hop_len: int = 128,
) -> torch.Tensor:
    """Short-window (2.90 ms hop at 44.1 kHz) log-RMS envelope + delta-envelope L1 loss (v7 port)."""
    with torch.autocast(wav_pred.device.type, enabled=False):
        p = wav_pred[:, 0].float() if wav_pred.ndim == 3 else wav_pred.float()
        t = wav_ref[:, 0].float() if wav_ref.ndim == 3 else wav_ref.float()
        if p.shape != t.shape:
            raise ValueError(f"log_rms_envelope_loss_44k shape mismatch: pred={tuple(p.shape)} vs ref={tuple(t.shape)}")
        if p.shape[-1] < win_len:
            return p.sum() * 0.0
        fp = p.unfold(-1, win_len, hop_len)
        ft = t.unfold(-1, win_len, hop_len)
        ep = 0.5 * torch.log(fp.square().mean(dim=-1) + 1e-8)
        with torch.no_grad():
            et = 0.5 * torch.log(ft.square().mean(dim=-1) + 1e-8)
        l_e = (ep - et).abs().mean()
        if ep.shape[-1] > 1:
            l_de = ((ep[:, 1:] - ep[:, :-1]) - (et[:, 1:] - et[:, :-1])).abs().mean()
            return l_e + 0.5 * l_de
        return l_e


def aux_mel_sharpness_loss_44k(
    y_hat: torch.Tensor,
    gt_mel: torch.Tensor,
    frame_mask: torch.Tensor,
    voiced_frame: torch.Tensor | None = None,
    l1_weight: float = 1.0,
    dt_weight: float = 0.25,
    df_weight: float = 0.30,
    raw_df_weight: float = 0.25,
    raw_dt_voiced_weight: float = 0.25,
) -> torch.Tensor:
    """128-mel 44.1 kHz auxiliary trunk loss with equal-band df/dt + voiced formant-contrast sharpness (v7 port)."""
    with torch.autocast(y_hat.device.type, enabled=False):
        fm_b = frame_mask[:, None, :].bool()
        yh = torch.where(fm_b, y_hat.float(), torch.zeros_like(y_hat, dtype=torch.float32))
        yt = torch.where(fm_b, gt_mel.float(), torch.zeros_like(gt_mel, dtype=torch.float32))
        M = yh.shape[1]
        fm = fm_b.float()
        fm_sum = fm.sum().clamp_min(1.0)
        l1 = ((yh - yt).abs() * fm).sum() / (fm_sum * float(M))

        dm = (frame_mask[:, 1:] & frame_mask[:, :-1])[:, None, :].float()
        dm_sum = (dm.sum() * float(M)).clamp_min(1.0)
        l_dt = (((yh[:, :, 1:] - yh[:, :, :-1]) - (yt[:, :, 1:] - yt[:, :, :-1])).abs() * dm).sum() / dm_sum

        df_p = yh[:, 1:, :] - yh[:, :-1, :]
        df_t = yt[:, 1:, :] - yt[:, :-1, :]
        df_err = (df_p - df_t).abs() * fm
        # Equal-band df weighting across low (0..41), mid (42..84), high (85..126) for 128-mel
        b1, b2 = M // 3, (2 * M) // 3
        df_low = df_err[:, :b1, :].sum() / (fm_sum * float(max(b1, 1)))
        df_mid = df_err[:, b1:b2, :].sum() / (fm_sum * float(max(b2 - b1, 1)))
        df_hi = df_err[:, b2:, :].sum() / (fm_sum * float(max(M - 1 - b2, 1)))
        l_df = (df_low + df_mid + df_hi) / 3.0

        total = float(l1_weight) * l1 + float(dt_weight) * l_dt + float(df_weight) * l_df

        if voiced_frame is not None and (raw_df_weight > 0.0 or raw_dt_voiced_weight > 0.0):
            vm = voiced_frame.bool() & frame_mask.bool()
            if raw_df_weight > 0.0 and vm.any():
                # Voiced mid-band formant contrast (bins 42..85 ~ 1.2-6 kHz)
                df_pm = df_p[:, b1:b2, :]
                df_tm = df_t[:, b1:b2, :]
                vc_p = df_pm.abs().mean(dim=1)[vm]
                vc_t = df_tm.abs().mean(dim=1)[vm]
                l_vcm = F.smooth_l1_loss(vc_p, vc_t, beta=0.05) + 0.25 * (df_pm - df_tm).abs().mean(dim=1)[vm].mean()
                total = total + float(raw_df_weight) * l_vcm

            if raw_dt_voiced_weight > 0.0 and yh.shape[-1] >= 17:
                vv = vm[:, 1:] & vm[:, :-1]
                dt_p_abs = (yh[:, :, 1:] - yh[:, :, :-1]).abs()
                dt_t_abs = (yt[:, :, 1:] - yt[:, :, :-1]).abs()
                win_terms = []
                for band in (slice(0, b1), slice(b1, b2), slice(b2, M)):
                    dp_b = dt_p_abs[:, band, :].mean(dim=1).unfold(1, 16, 8)
                    dt_b = dt_t_abs[:, band, :].mean(dim=1).unfold(1, 16, 8)
                    vv_w = vv.float().unfold(1, 16, 8)
                    cnt = vv_w.sum(dim=-1)
                    ok = cnt >= 4.0
                    if ok.any():
                        mp = (dp_b * vv_w).sum(dim=-1)[ok] / cnt[ok]
                        mt = (dt_b * vv_w).sum(dim=-1)[ok] / cnt[ok]
                        win_terms.append((torch.log(0.02 + mp) - torch.log(0.02 + mt)).abs().mean())
                if win_terms:
                    total = total + float(raw_dt_voiced_weight) * torch.stack(win_terms).mean()
        return total


class YINAlignedHarmonicCurvatureLoss44k(nn.Module):
    """44.1 kHz exact port of v7 `YINAlignedHarmonicCurvatureLoss` (n_fft=2048, hop=512 = 46.4 ms / 11.6 ms).

    Enforces phase-coherent harmonic comb peaks aligned to exact YIN F0 on voiced frames (50..550 Hz),
    suppressing broadband noise fill inside voiced vowels without crushing natural breathiness.
    """

    def __init__(self, n_fft: int = 2048, hop: int = 512, max_harmonics: int = 15):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
        self.register_buffer("harmonics", torch.arange(1, max_harmonics + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("n_idx", torch.arange(n_fft, dtype=torch.float32), persistent=False)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        f0_hz_crop: torch.Tensor,
        voiced_crop: torch.Tensor,
    ) -> torch.Tensor:
        """pred/target: [B, 1, L]; f0_hz_crop/voiced_crop: [B, T_crop] aligned with hop=512."""
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            half_hop = self.hop // 2
            if p.shape[-1] < half_hop + self.n_fft:
                return p.sum() * 0.0

            frames_p = p[:, half_hop:].unfold(-1, self.n_fft, self.hop)
            frames_t = t[:, half_hop:].unfold(-1, self.n_fft, self.hop)
            Nf = frames_p.shape[1]
            off = self.n_fft // (2 * self.hop)  # 2 for n_fft=2048, hop=512
            f0_aligned = f0_hz_crop[:, off : off + Nf].float()
            v_aligned = (voiced_crop[:, off : off + Nf] > 0.5)
            if f0_aligned.shape[1] < Nf:
                Nf = f0_aligned.shape[1]
                frames_p = frames_p[:, :Nf]
                frames_t = frames_t[:, :Nf]
            if Nf <= 0:
                return p.sum() * 0.0

            with torch.no_grad():
                rms = torch.sqrt(frames_t.square().mean(dim=-1) + 1e-12)
                voiced = v_aligned & (rms >= 0.02) & (f0_aligned >= 50.0) & (f0_aligned <= 550.0)
                v_b, v_t = voiced.nonzero(as_tuple=True)
            if v_b.numel() == 0:
                return p.sum() * 0.0

            with torch.no_grad():
                f0 = f0_aligned[v_b, v_t]
                h_freqs = f0[:, None] * self.harmonics[None, :]
                valid_h = h_freqs < (0.5 * float(SAMPLE_RATE_44K) - 200.0)
                angles = (-2.0 * math.pi / float(SAMPLE_RATE_44K)) * h_freqs[:, :, None] * self.n_idx[None, None, :]
                cos_w = torch.cos(angles) * self.window[None, None, :]
                sin_w = torch.sin(angles) * self.window[None, None, :]

                gt_v = frames_t[v_b, v_t, :]
                sg_re = torch.bmm(cos_w, gt_v.unsqueeze(-1)).squeeze(-1)
                sg_im = torch.bmm(sin_w, gt_v.unsqueeze(-1)).squeeze(-1)
                sg_h = torch.complex(sg_re, sg_im)
                sg_abs = sg_h.abs()
                ug = sg_h / sg_abs.clamp_min(1e-8)
                cg = ug[:, :-2] * ug[:, 1:-1].conj().square() * ug[:, 2:]
                valid_trip = valid_h[:, :-2] & valid_h[:, 1:-1] & valid_h[:, 2:]
                sg_pow = sg_abs.square()
                w = torch.minimum(torch.minimum(sg_pow[:, :-2], sg_pow[:, 1:-1]), sg_pow[:, 2:])
                w = torch.where(valid_trip & (w > 1e-12), w, torch.zeros_like(w))
                w_sum = w.sum()
                p_floor = (0.05 * sg_abs).clamp_min(1e-3)
            if float(w_sum.item()) <= 1e-12:
                return p.sum() * 0.0

            pr_v = frames_p[v_b, v_t, :]
            sp_re = torch.bmm(cos_w, pr_v.unsqueeze(-1)).squeeze(-1)
            sp_im = torch.bmm(sin_w, pr_v.unsqueeze(-1)).squeeze(-1)
            sp_h = torch.complex(sp_re, sp_im)
            sp_abs = torch.sqrt(sp_re.square() + sp_im.square() + p_floor.square())
            up = sp_h / sp_abs
            cp = up[:, :-2] * up[:, 1:-1].conj().square() * up[:, 2:]
            cos_err = (1.0 - (cp * cg.conj()).real).clamp(0.0, 2.0)
            return (w * cos_err).sum() / w_sum.clamp_min(1e-12)
