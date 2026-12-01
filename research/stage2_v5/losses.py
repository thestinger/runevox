"""Stage 2 v5 losses:
  - Fixed factor_gaussian_pitch_nll_and_posterior_v5 (no slope diffs across unvoiced gaps!)
  - PonderNet geometric prior KL loss
  - Acoustic mel loss + optional raw-unit voiced vc_mid contrast & voiced-interior dt losses
  - YIN-aligned harmonic phase-curvature loss (fixes vocos_v4 autocorr 75-400 Hz F0 mismatch!)
"""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from research.stage2_v3.features import N_MELS, SAMPLE_RATE, unstandardize_for_v4
from research.stage2_v3.losses import (
    acoustic_mel_loss,
    bounded_duration_loss,
    continuous_voicing_bce_loss,
    log_rms_envelope_loss,
    phrase_style_gaussian_nll,
    rms_knots_loss,
    stage2_fm_loss,
    stage2_hinge_d_loss,
    stage2_hinge_g_loss,
)
from research.vocos_v4.features import periodic_hann


def factor_gaussian_pitch_nll_and_posterior_v5(
    f0_a: torch.Tensor,
    f0_B: torch.Tensor,
    f0_sigma: torch.Tensor,
    f0_target: torch.Tensor,
    f0_obs_mask: torch.Tensor,
    phone_mask: torch.Tensor,
    has_pitch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact masked rank-K Woodbury/Cholesky Gaussian NLL + strictly-adjacent voiced knot slope loss."""
    B_sz, P, _, K = f0_B.shape
    dev = f0_a.device
    eye_k = torch.eye(K, device=dev, dtype=torch.float32)

    nll_list = []
    slope_list = []
    z_post = torch.zeros((B_sz, K), device=dev, dtype=torch.float32)

    for b in range(B_sz):
        if not bool(has_pitch[b].item()):
            continue
        obs = (f0_obs_mask[b] & phone_mask[b, :, None]).reshape(-1)
        obs_idx = obs.nonzero(as_tuple=True)[0]
        M = int(obs_idx.numel())
        if M == 0:
            continue
        a_v = f0_a[b].float().reshape(-1)[obs_idx]
        B_v = f0_B[b].float().reshape(-1, K)[obs_idx]
        sig_v = f0_sigma[b].float().reshape(-1)[obs_idx].clamp_min(0.05)
        q_v = f0_target[b].float().reshape(-1)[obs_idx]

        r = q_v - a_v
        inv_var = 1.0 / (sig_v * sig_v)
        Bt_Dinv = B_v.transpose(0, 1) * inv_var[None, :]
        C = eye_k + torch.matmul(Bt_Dinv, B_v)
        L = torch.linalg.cholesky(C)
        rhs = torch.matmul(Bt_Dinv, r)
        u = torch.linalg.solve_triangular(L, rhs[:, None], upper=False).squeeze(-1)
        m = torch.linalg.solve_triangular(L.transpose(0, 1), u[:, None], upper=True).squeeze(-1)
        z_post[b] = m

        quad = ((r * r) * inv_var).sum() - (u * u).sum()
        logdet = (2.0 * torch.log(sig_v)).sum() + 2.0 * torch.diagonal(L).clamp_min(1e-6).log().sum()
        nll_b = 0.5 * (quad.clamp_min(0.0) + logdet + float(M) * math.log(2.0 * math.pi)) / float(M)
        nll_list.append(nll_b)

        # Strictly adjacent observed half-phone knots only (never diff across unvoiced gaps!)
        if M >= 2:
            adj = (obs_idx[1:] - obs_idx[:-1]) == 1
            if adj.any():
                dq = (q_v[1:] - q_v[:-1])[adj]
                da = (a_v[1:] - a_v[:-1])[adj]
                post_v = a_v + torch.matmul(B_v, m)
                dp = (post_v[1:] - post_v[:-1])[adj]
                sl_b = 0.5 * F.smooth_l1_loss(da, dq, beta=0.25) + 0.5 * F.smooth_l1_loss(dp, dq, beta=0.25)
                slope_list.append(sl_b)

    nll_loss = torch.stack(nll_list).mean() if nll_list else f0_a.sum() * 0.0
    slope_loss = torch.stack(slope_list).mean() if slope_list else f0_a.sum() * 0.0
    return nll_loss, slope_loss, z_post


def ponder_kl_loss(p_halt: torch.Tensor, lambda_p: float = 0.40) -> torch.Tensor:
    """KL(p_halt || truncated Geo(lambda_p)) for PonderNet adaptive halting."""
    K = p_halt.shape[-1]
    prior = []
    rem = 1.0
    for k in range(K):
        pk = rem * lambda_p if k < K - 1 else rem
        prior.append(pk)
        rem *= 1.0 - lambda_p
    q = torch.tensor(prior, device=p_halt.device, dtype=torch.float32).clamp_min(1e-6)
    p = p_halt.float().clamp_min(1e-6)
    return (p * (torch.log(p) - torch.log(q[None, :]))).sum(dim=-1).mean()


def acoustic_mel_loss_v5(
    y_hat: torch.Tensor,
    mel_std: torch.Tensor,
    frame_mask: torch.Tensor,
    voiced_frame: torch.Tensor | None = None,
    l1_weight: float = 1.0,
    dt_weight: float = 0.25,
    df_weight: float = 0.30,
    raw_df_weight: float = 0.15,
    raw_dt_voiced_weight: float = 0.10,
) -> tuple[torch.Tensor, dict]:
    """Standardized mel L1/dt/df + optional raw-unit voiced mid-band contrast & voiced-interior dt matching."""
    base, stats = acoustic_mel_loss(
        y_hat, mel_std, frame_mask, l1_weight=l1_weight, dt_weight=dt_weight, df_weight=df_weight
    )
    total = base

    if (raw_df_weight > 0.0 or raw_dt_voiced_weight > 0.0) and voiced_frame is not None:
        yr_p = unstandardize_for_v4(y_hat.float())
        yr_t = unstandardize_for_v4(mel_std.float())
        vm = voiced_frame & frame_mask

        if raw_df_weight > 0.0 and vm.any():
            # Match local voiced raw log-mel |Delta_f| in mid band (bins 36..69) + signed raw Delta_f anchor
            df_p_mid = yr_p[:, 37:70, :] - yr_p[:, 36:69, :]
            df_t_mid = yr_t[:, 37:70, :] - yr_t[:, 36:69, :]
            vc_p = df_p_mid.abs().mean(dim=1)[vm]
            vc_t = df_t_mid.abs().mean(dim=1)[vm]
            l_vcm = F.smooth_l1_loss(vc_p, vc_t, beta=0.05) + 0.25 * (df_p_mid - df_t_mid).abs().mean(dim=1)[vm].mean()
            total = total + float(raw_df_weight) * l_vcm
            stats["raw_vcm"] = float(l_vcm.detach())

        if raw_dt_voiced_weight > 0.0:
            # Match local voiced-interior temporal detail log(0.02 + mean(|Delta_t|)) over 16-frame stride-8 windows
            vv = vm[:, 1:] & vm[:, :-1]
            dt_p = (yr_p[:, :, 1:] - yr_p[:, :, :-1]).abs()  # [B, 100, T-1]
            dt_t = (yr_t[:, :, 1:] - yr_t[:, :, :-1]).abs()
            win_terms = []
            Tm1 = dt_p.shape[-1]
            if Tm1 >= 16:
                for band in (slice(0, 36), slice(36, 70), slice(70, 100)):
                    dp_b = dt_p[:, band, :].mean(dim=1).unfold(1, 16, 8)  # [B, W, 16]
                    dt_b = dt_t[:, band, :].mean(dim=1).unfold(1, 16, 8)
                    vv_w = vv.float().unfold(1, 16, 8)
                    cnt = vv_w.sum(dim=-1)
                    ok = cnt >= 4.0
                    if ok.any():
                        mp = (dp_b * vv_w).sum(dim=-1)[ok] / cnt[ok]
                        mt = (dt_b * vv_w).sum(dim=-1)[ok] / cnt[ok]
                        win_terms.append((torch.log(0.02 + mp) - torch.log(0.02 + mt)).abs().mean())
            if win_terms:
                l_dtv = torch.stack(win_terms).mean()
                total = total + float(raw_dt_voiced_weight) * l_dtv
                stats["raw_dtv"] = float(l_dtv.detach())

    return total, stats


class YINAlignedHarmonicCurvatureLoss(nn.Module):
    """Harmonic phase-curvature loss using the EXACT centered YIN F0 & voicing fed to the acoustic generator.

    Fixes the 75..400 Hz autocorrelation mismatch in vocos_v4.losses.HarmonicCurvatureLoss and supports
    both Vocos(GT mel) and recorded-PCM reference waveforms.
    """

    def __init__(self, n_fft: int = 1024, hop: int = 256):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", periodic_hann(n_fft, dtype=torch.float32), persistent=False)
        self.register_buffer("harmonics", torch.arange(1, 14, dtype=torch.float32), persistent=False)
        self.register_buffer("n_idx", torch.arange(n_fft, dtype=torch.float32), persistent=False)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        f0_hz_crop: torch.Tensor,
        voiced_crop: torch.Tensor,
    ) -> torch.Tensor:
        """pred/target: [B, 1, L]; f0_hz_crop/voiced_crop: [B, T_crop] aligned with hop=256."""
        with torch.autocast(pred.device.type, enabled=False):
            p = pred[:, 0].float() if pred.ndim == 3 else pred.float()
            t = target[:, 0].float() if target.ndim == 3 else target.float()
            half_hop = self.hop // 2
            if p.shape[-1] < half_hop + self.n_fft:
                return p.sum() * 0.0

            # YIN frame `i` on the reflected (1024, 256) lattice is centered at sample `i * 256 + 128`.
            # Starting the unpadded 1024-sample window at `half_hop = 128` centers window `k` at
            # `128 + k * 256 + 512 = (k + 2) * 256 + 128`, matching YIN frame `k + 2` with 0-sample lag.
            frames_p = p[:, half_hop:].unfold(-1, self.n_fft, self.hop)  # [B, Nf, 1024]
            frames_t = t[:, half_hop:].unfold(-1, self.n_fft, self.hop)
            Nf = frames_p.shape[1]
            off = self.n_fft // (2 * self.hop)  # 2 for n_fft=1024, hop=256
            f0_aligned = f0_hz_crop[:, off : off + Nf].float()
            v_aligned = voiced_crop[:, off : off + Nf].bool()
            if f0_aligned.shape[1] < Nf:
                Nf = f0_aligned.shape[1]
                frames_p = frames_p[:, :Nf]
                frames_t = frames_t[:, :Nf]

            with torch.no_grad():
                rms = torch.sqrt(frames_t.square().mean(dim=-1))
                voiced = v_aligned & (rms >= 0.02) & (f0_aligned >= 65.0) & (f0_aligned <= 550.0)
                v_b, v_t = voiced.nonzero(as_tuple=True)
                if v_b.numel() == 0:
                    return p.sum() * 0.0

                f0 = f0_aligned[v_b, v_t]  # [Nv]
                h_freqs = f0[:, None] * self.harmonics[None, :]  # [Nv, 13]
                valid_h = h_freqs < (0.5 * float(SAMPLE_RATE) - 100.0)
                angles = (-2.0 * np.pi / float(SAMPLE_RATE)) * h_freqs[:, :, None] * self.n_idx[None, None, :]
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
                if float(w_sum.item()) <= 1e-12:
                    return p.sum() * 0.0
                p_floor = (0.05 * sg_abs).clamp_min(1e-3)

            pr_v = frames_p[v_b, v_t, :]
            sp_re = torch.bmm(cos_w, pr_v.unsqueeze(-1)).squeeze(-1)
            sp_im = torch.bmm(sin_w, pr_v.unsqueeze(-1)).squeeze(-1)
            sp_h = torch.complex(sp_re, sp_im)
            sp_abs = torch.sqrt(sp_re.square() + sp_im.square() + p_floor.square())
            up = sp_h / sp_abs
            cp = up[:, :-2] * up[:, 1:-1].conj().square() * up[:, 2:]
            cos_err = (1.0 - (cp * cg.conj()).real).clamp(0.0, 2.0)
            return (w * cos_err).sum() / w_sum.clamp_min(1e-12)
