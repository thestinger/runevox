"""Full-band multi-res spectral loss, differentiable harmonic phase-curvature loss, and Hinge/FM GAN losses."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .discriminators import CRITIC_WEIGHTS
from .features import MEL_FLOOR, SAMPLE_RATE, periodic_hann, slaney_mel_basis


class MultiResSpectralLoss(nn.Module):
    """Computes full-band multi-res log-mel L1 and full-bin linear-STFT loss in IEEE FP32."""

    def __init__(self, resolutions=((512, 128, 64), (1024, 256, 100), (2048, 512, 128))):
        super().__init__()
        self.resolutions = resolutions
        for i, (n_fft, _hop, n_mels) in enumerate(resolutions):
            self.register_buffer(f"win_{i}", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
            self.register_buffer(f"mel_{i}", slaney_mel_basis(n_fft=n_fft, n_mels=n_mels), persistent=False)
            weights = torch.ones(n_fft // 2 + 1, dtype=torch.float32)
            weights[n_fft // 4] = 1.25
            weights[n_fft // 2] = 1.25
            weights = weights / weights.mean()
            self.register_buffer(f"bin_w_{i}", weights[None, :, None], persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            mel_losses, lin_log_losses, lin_sc_losses = [], [], []
            for i, (n_fft, hop, _n_mels) in enumerate(self.resolutions):
                win = getattr(self, f"win_{i}")
                basis = getattr(self, f"mel_{i}")
                bin_w = getattr(self, f"bin_w_{i}")
                sp = torch.stft(p, n_fft, hop_length=hop, win_length=n_fft, window=win, center=False, return_complex=True)
                with torch.no_grad():
                    st = torch.stft(t, n_fft, hop_length=hop, win_length=n_fft, window=win, center=False, return_complex=True)
                    mt = torch.sqrt(st.real.square() + st.imag.square() + 1e-12)
                    mel_t = torch.matmul(basis, mt).clamp_min(MEL_FLOOR).log()
                    log_mt = mt.clamp_min(MEL_FLOOR).log()
                    norm_mt = torch.linalg.vector_norm(mt, dim=(1, 2)).clamp_min(1e-5)
                mp = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12)
                mel_p = torch.matmul(basis, mp).clamp_min(MEL_FLOOR).log()
                mel_losses.append((mel_p - mel_t).abs().mean())

                log_mp = mp.clamp_min(MEL_FLOOR).log()
                lin_log_losses.append(((log_mp - log_mt).abs() * bin_w).mean())
                sc = torch.linalg.vector_norm(mp - mt, dim=(1, 2)) / norm_mt
                lin_sc_losses.append(sc.mean())

            l_mel = torch.stack(mel_losses).mean()
            l_lin_log = torch.stack(lin_log_losses).mean()
            l_lin_sc = torch.stack(lin_sc_losses).mean()
            return l_mel, l_lin_log + l_lin_sc, l_lin_log, l_lin_sc


class HarmonicCurvatureLoss(nn.Module):
    """Differentiable polarity- and shift-invariant circular harmonic phase-curvature loss (training-only).

    Estimates F0 purely from detached training GT waveforms on 1024/256 Hann frames (RMS >= 0.03,
    autocorrelation >= 0.65 over 75..400 Hz), evaluates exact continuous-frequency DTFT coefficients
    at exact integer multiples h*F0 (h=1..13) so pure time shifts cancel exactly even at low F0 (75-80 Hz),
    and penalizes 1 - cos(Delta^2 phi_pred - Delta^2 phi_GT) for h=2..12 weighted by weakest GT triplet power.
    Zero F0 or extra inputs are needed at inference.
    """

    def __init__(self):
        super().__init__()
        self.n_fft = 1024
        self.hop = 256
        self.lag_lo = int(SAMPLE_RATE / 400.0)  # 55
        self.lag_hi = int(SAMPLE_RATE / 75.0)  # 294
        self.register_buffer("window", periodic_hann(self.n_fft, dtype=torch.float32), persistent=False)
        self.register_buffer("harmonics", torch.arange(1, 14, dtype=torch.float32), persistent=False)
        self.register_buffer("n_idx", torch.arange(self.n_fft, dtype=torch.float32), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            if p.shape[-1] < self.n_fft:
                return p.sum() * 0.0

            with torch.no_grad():
                frames_t = t.unfold(-1, self.n_fft, self.hop)  # [B, T, 1024]
                rms = torch.sqrt(frames_t.square().mean(dim=-1))
                seg0 = frames_t - frames_t.mean(dim=-1, keepdim=True)
                f_seg = torch.fft.rfft(seg0, n=2 * self.n_fft, dim=-1)
                ac = torch.fft.irfft(f_seg.real.square() + f_seg.imag.square(), n=2 * self.n_fft, dim=-1)[..., : self.n_fft]
                ac_norm = ac / ac[..., :1].clamp_min(1e-8)
                peak_val, peak_rel = ac_norm[..., self.lag_lo : self.lag_hi + 1].max(dim=-1)
                voiced = (rms >= 0.03) & (peak_val >= 0.65)
                v_b, v_t = voiced.nonzero(as_tuple=True)
                has_voiced = v_b.numel() > 0
                if has_voiced:
                    f0 = float(SAMPLE_RATE) / (float(self.lag_lo) + peak_rel[v_b, v_t].float())  # [Nv]
                    h_freqs = f0[:, None] * self.harmonics[None, :]  # [Nv, 13]
                    valid_h = h_freqs < (0.5 * float(SAMPLE_RATE) - 100.0)
                    angles = (-2.0 * np.pi / float(SAMPLE_RATE)) * h_freqs[:, :, None] * self.n_idx[None, None, :]  # [Nv, 13, 1024]
                    cos_w = torch.cos(angles) * self.window[None, None, :]
                    sin_w = torch.sin(angles) * self.window[None, None, :]
                    gt_v = frames_t[v_b, v_t, :]  # [Nv, 1024]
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
                    has_voiced = float(w_sum.item()) > 1e-12
                    if has_voiced:
                        p_floor = (0.05 * sg_abs).clamp_min(1e-3)

            if not has_voiced:
                return p.sum() * 0.0

            frames_p = p.unfold(-1, self.n_fft, self.hop)  # [B, T, 1024]
            pred_v = frames_p[v_b, v_t, :]  # [Nv, 1024]
            sp_re = torch.bmm(cos_w, pred_v.unsqueeze(-1)).squeeze(-1)
            sp_im = torch.bmm(sin_w, pred_v.unsqueeze(-1)).squeeze(-1)
            sp_h = torch.complex(sp_re, sp_im)
            sp_denom = torch.maximum(sp_h.abs(), p_floor)
            up = sp_h / sp_denom
            cp = up[:, :-2] * up[:, 1:-1].conj().square() * up[:, 2:]
            err = 1.0 - (cp.real * cg.real + cp.imag * cg.imag)
            return (w * err).sum() / w_sum


def sample_pair_aug(batch_size: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    signs = np.where(rng.integers(0, 2, size=batch_size) == 0, -1.0, 1.0)
    db = rng.uniform(-3.0, 3.0, size=batch_size)
    scales = (signs * (10.0 ** (db / 20.0))).astype(np.float32)
    return torch.from_numpy(scales).to(device=device)[:, None, None]


def discriminator_hinge_loss(
    real_logits: list[torch.Tensor],
    fake_logits: list[torch.Tensor],
    critic_weights: tuple[float, ...] = CRITIC_WEIGHTS,
) -> torch.Tensor:
    terms = [
        w * (F.relu(1.0 - r.float()).mean() + F.relu(1.0 + f.float()).mean())
        for w, r, f in zip(critic_weights, real_logits, fake_logits, strict=True)
    ]
    return torch.stack(terms).sum()


def generator_hinge_loss(
    fake_logits: list[torch.Tensor],
    critic_weights: tuple[float, ...] = CRITIC_WEIGHTS,
) -> torch.Tensor:
    terms = [w * (-f.float().mean()) for w, f in zip(critic_weights, fake_logits, strict=True)]
    return torch.stack(terms).sum()


def feature_matching_loss(
    real_fmaps: list[list[torch.Tensor]],
    fake_fmaps: list[list[torch.Tensor]],
    critic_weights: tuple[float, ...] = CRITIC_WEIGHTS,
) -> torch.Tensor:
    critic_terms = []
    for w, r_layers, f_layers in zip(critic_weights, real_fmaps, fake_fmaps, strict=True):
        layer_terms = [(r.detach().float() - f.float()).abs().mean() for r, f in zip(r_layers, f_layers, strict=True)]
        critic_terms.append(w * torch.stack(layer_terms).sum())
    return torch.stack(critic_terms).sum()
