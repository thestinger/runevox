"""RuneVox v7 Phone-Rate Planner (`PhonePlannerV7`) supporting 4 head-to-head prosody decoders:
  - `det`  : Clean structural deterministic floor on shared A=S*L knots (zero quantile stretching)
  - `flow` : Phone-rate OT-CFM (`ProsodyFlow`, 4-6 Euler steps, ~0.42M velocity net)
  - `crf`  : Exact 1D Linear-Chain Categorical Pitch CRF (`PitchCRF`, 0.5-st grid + signed slope logits, Viterbi/FFBS)
  - `slope`: Bounded Leaky-Integrated Slope Gaussian (`LeakySlope`, lambda=0.90 + utterance slope-std matching)

All 4 arms share:
  - Identical upgraded ConvNeXt + RoPE phone-rate backbone (`D=192, exp=512` default; `D=128/256` ablatable)
  - Identical 22-dim deterministic linguistic/prosodic side features (ablatable vs base 10)
  - Identical duration categorical + bounded-rate group budget head
  - Identical 2D Cholesky phrase baseline head `[mu_f0, rmed]` (no span stretching!)
  - Identical shared-boundary voicing head over acoustic phones (`~is_stress`) + unified morphology M(.)
  - Identical `A = S*L` shared-boundary + midpoint knot renderer & logged soft speaker safety rail
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from research.stage2_v3.features import (
    COMB_ST_MAX,
    COMB_ST_MIN,
    MAX_DURATION,
    VOCAB_SIZE,
    allocate_group_bounded_durations,
    build_frame_expansion_indices,
    interpolate_voicing_logits_to_frames,
    is_separator_phone,
)
from research.stage2_v3.model import RMSNorm, RoPEAttentionBlock, SymmetricConvNeXtBlock

from .data import F0_KNOT_SCALE_ST, RMS_KNOT_SCALE
from .features import (
    NUM_PHONE_CLASSES,
    SIDE_FEAT_DIM_V7,
    apply_voicing_morphology_np,
    build_acoustic_knot_spans,
    is_pause_sep_phone_np,
    is_pause_sep_phone_torch,
    is_plain_space_phone_torch,
    render_shared_knots_np,
)


def unpack_knot_pairs_to_flat(y_pair: torch.Tensor, ac_lens: torch.Tensor) -> list[torch.Tensor]:
    """Unpack `[B, N_max+1, 2]` (boundary, mid) pairs into exact per-utterance `[2*N_b + 1]` vectors."""
    out = []
    B = y_pair.shape[0]
    for b in range(B):
        N = int(ac_lens[b].item())
        bm = y_pair[b, :N, :2].reshape(2 * N)
        end_b = y_pair[b, N : N + 1, 0]
        out.append(torch.cat([bm, end_b], dim=0))
    return out


class PhraseBaselineHeadV7(nn.Module):
    """Additive + bounded-rate duration group budget + 2D Cholesky phrase baseline `[mu_f0, rmed]`."""

    RATE_LOG_BOUND = math.log(1.25)

    def __init__(self, dim: int = 192, dropout: float = 0.10):
        super().__init__()
        self.fc1 = nn.Linear(2 * dim + 4, 96, bias=False)
        self.drop = nn.Dropout(dropout)
        # 2 duration rates + 2 baseline means + 3 Cholesky entries (L00, L10, L11) = 7
        self.fc2 = nn.Linear(96, 7, bias=False)

    def forward(
        self,
        h_phone: torch.Tensor,
        exp_dur: torch.Tensor,
        phone_mask: torch.Tensor,
        phone_lens: torch.Tensor,
        is_stress: torch.Tensor,
        is_sep: torch.Tensor,
        side_feats: torch.Tensor,
    ) -> dict:
        B = h_phone.shape[0]
        m = phone_mask[:, :, None].float()
        denom = m.sum(dim=1).clamp_min(1.0)
        mean_h = (h_phone.float() * m).sum(dim=1) / denom
        last_idx = (phone_lens - 1).clamp_min(0)
        last_h = h_phone.float()[torch.arange(B, device=h_phone.device), last_idx]
        log_p = (torch.log(phone_lens.float().clamp_min(1.0)) / math.log(256.0))[:, None]
        stress_f = (is_stress.float() * phone_mask.float()).sum(dim=1, keepdim=True) / denom
        space_f = (side_feats[:, :, 4].float() * phone_mask.float()).sum(dim=1, keepdim=True) / denom
        punct_f = (side_feats[:, :, 5].float() * phone_mask.float()).sum(dim=1, keepdim=True) / denom

        inp = torch.cat([mean_h, last_h, log_p, stress_f, space_f, punct_f], dim=-1).to(h_phone.dtype)
        out = self.fc2(self.drop(F.silu(self.fc1(inp)))).float()

        sep_m = (phone_mask & (~is_stress) & is_sep).float()
        lex_m = (phone_mask & (~is_stress) & (~is_sep)).float()
        cap = float(MAX_DURATION - 1)
        excess = (exp_dur.float() - 1.0).clamp_min(0.0)
        e_lex_base = (excess * lex_m).sum(dim=1)
        e_sep_base = (excess * sep_m).sum(dim=1)
        rate_lex = torch.exp(self.RATE_LOG_BOUND * torch.tanh(out[:, 0]))
        rate_sep = torch.exp(self.RATE_LOG_BOUND * torch.tanh(out[:, 1]))
        e_lex_pred = torch.minimum(rate_lex * e_lex_base, cap * lex_m.sum(dim=1))
        e_sep_pred = torch.minimum(rate_sep * e_sep_base, cap * sep_m.sum(dim=1))

        base_mean = out[:, 2:4]
        L = torch.zeros((B, 2, 2), device=h_phone.device, dtype=torch.float32)
        L[:, 0, 0] = F.softplus(out[:, 4]) + 0.05
        L[:, 1, 0] = out[:, 5]
        L[:, 1, 1] = F.softplus(out[:, 6]) + 0.05
        return dict(
            e_lex_pred=e_lex_pred,
            e_sep_pred=e_sep_pred,
            rate_lex=rate_lex,
            rate_sep=rate_sep,
            base_mean=base_mean,
            base_L=L,
        )

    def sample_baseline(
        self, mean: torch.Tensor, L: torch.Tensor, temperature: float = 0.0, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        if temperature <= 0.0:
            return mean
        eps = torch.randn(mean.shape, device=mean.device, dtype=torch.float32, generator=generator) * float(temperature)
        return mean + torch.bmm(L, eps.unsqueeze(-1)).squeeze(-1)


class AdaLNConvNeXtBlock(nn.Module):
    """Lightweight ConvNeXt block modulated by global time+style conditioning via AdaLN-zero."""

    def __init__(self, dim: int = 128, expansion: int = 256, kernel_size: int = 5, dilation: int = 1, cond_dim: int = 128):
        super().__init__()
        self.norm = RMSNorm(dim, channel_first=True)
        pad = ((kernel_size - 1) * dilation) // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim, bias=False)
        self.pw1 = nn.Conv1d(dim, expansion, 1, bias=False)
        self.pw2 = nn.Conv1d(expansion, dim, 1, bias=False)
        self.ada = nn.Linear(cond_dim, 3 * dim, bias=True)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x_cf: torch.Tensor, mask_cf: torch.Tensor, g_cond: torch.Tensor) -> torch.Tensor:
        scale, shift, gate = self.ada(g_cond).chunk(3, dim=-1)  # each [B, D]
        h = self.norm(x_cf) * (1.0 + scale[:, :, None]) + shift[:, :, None]
        h = self.dwconv(h * mask_cf) * mask_cf
        h = self.pw2(F.silu(self.pw1(h)))
        return (x_cf + h * (1.0 + gate[:, :, None])) * mask_cf


class AdaLNRoPEBlock(nn.Module):
    """RoPE self-attention block with AdaLN conditioning for global intonation coherence in ProsodyFlow."""

    def __init__(self, dim: int = 128, heads: int = 4, expansion: int = 256, cond_dim: int = 128):
        super().__init__()
        self.attn = RoPEAttentionBlock(dim=dim, heads=heads, expansion=expansion, dropout=0.0)
        self.ada = nn.Linear(cond_dim, 2 * dim, bias=True)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, g_cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.ada(g_cond).chunk(2, dim=-1)
        m = mask[:, :, None].to(x.dtype)
        xin = (x * (1.0 + scale[:, None, :]) + shift[:, None, :]) * m
        return self.attn(xin, mask)


# ======================================================================================
# Arm 0: Clean Deterministic Floor (`DetProsodyHead`)
# ======================================================================================
class DetProsodyHead(nn.Module):
    def __init__(self, enc_dim: int = 192, head_dim: int = 128, dropout: float = 0.08):
        super().__init__()
        self.in_proj = nn.Linear(enc_dim + 1 + 2, head_dim, bias=False)
        self.blocks = nn.ModuleList([
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=1, dropout=dropout),
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=2, dropout=dropout),
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=4, dropout=dropout),
        ])
        self.norm = RMSNorm(head_dim)
        self.out_proj = nn.Linear(head_dim, 4, bias=True)

    def forward(self, h_kn: torch.Tensor, log_dur: torch.Tensor, base_std: torch.Tensor, kn_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = h_kn.shape
        b_exp = base_std[:, None, :].expand(B, L, 2).to(h_kn.dtype)
        x = self.in_proj(torch.cat([h_kn, log_dur[:, :, None].to(h_kn.dtype), b_exp], dim=-1))
        m_cf = kn_mask[:, None, :].to(x.dtype)
        xcf = x.transpose(1, 2) * m_cf
        for blk in self.blocks:
            xcf = blk(xcf, m_cf)
        return self.out_proj(self.norm(xcf.transpose(1, 2))).float() * kn_mask[:, :, None].float()


# ======================================================================================
# Arm A: Phone-Rate Conditional Flow Matching (`ProsodyFlowHead`, Lead + Opus)
# ======================================================================================
class ProsodyFlowHead(nn.Module):
    """OT-CFM velocity network over [f0_b, f0_m, rms_b, rms_m] at acoustic-phone rate (~0.42M params)."""

    def __init__(self, enc_dim: int = 192, flow_dim: int = 128):
        super().__init__()
        self.flow_dim = flow_dim
        self.cond_proj = nn.Linear(enc_dim + 1 + 2, flow_dim, bias=False)
        self.y_in = nn.Linear(4, flow_dim, bias=True)
        self.t_mlp = nn.Sequential(
            nn.Linear(32 + 2, flow_dim, bias=True),
            nn.SiLU(),
            nn.Linear(flow_dim, flow_dim, bias=True),
            nn.SiLU(),
        )
        self.conv_blocks = nn.ModuleList([
            AdaLNConvNeXtBlock(flow_dim, flow_dim * 2, kernel_size=5, dilation=1, cond_dim=flow_dim),
            AdaLNConvNeXtBlock(flow_dim, flow_dim * 2, kernel_size=5, dilation=2, cond_dim=flow_dim),
            AdaLNConvNeXtBlock(flow_dim, flow_dim * 2, kernel_size=5, dilation=4, cond_dim=flow_dim),
        ])
        self.attn_block = AdaLNRoPEBlock(flow_dim, heads=4, expansion=flow_dim * 2, cond_dim=flow_dim)
        self.out_norm = RMSNorm(flow_dim)
        self.out_proj = nn.Linear(flow_dim, 4, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        half = 16
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / float(half))
        self.register_buffer("t_freqs", freqs, persistent=False)

    def _time_embed(self, t: torch.Tensor, base_std: torch.Tensor) -> torch.Tensor:
        ang = (t[:, None].float() * 100.0) * self.t_freqs[None, :]
        te = torch.cat([torch.sin(ang), torch.cos(ang), base_std.float()], dim=-1)
        return self.t_mlp(te.to(self.y_in.weight.dtype))

    def velocity(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor,
        h_kn: torch.Tensor,
        log_dur: torch.Tensor,
        base_std: torch.Tensor,
        kn_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L, _ = h_kn.shape
        dtype = self.y_in.weight.dtype
        b_exp = base_std[:, None, :].expand(B, L, 2).to(dtype)
        cond = self.cond_proj(torch.cat([h_kn.to(dtype), log_dur[:, :, None].to(dtype), b_exp], dim=-1))
        g_cond = self._time_embed(t, base_std)
        x = (self.y_in(y_t.to(dtype)) + cond) * kn_mask[:, :, None].to(dtype)
        m_cf = kn_mask[:, None, :].to(dtype)
        xcf = x.transpose(1, 2)
        for blk in self.conv_blocks:
            xcf = blk(xcf, m_cf, g_cond)
        x = self.attn_block(xcf.transpose(1, 2), kn_mask, g_cond)
        return self.out_proj(self.out_norm(x)).float() * kn_mask[:, :, None].float()

    @torch.inference_mode()
    def sample(
        self,
        h_kn: torch.Tensor,
        log_dur: torch.Tensor,
        base_std: torch.Tensor,
        kn_mask: torch.Tensor,
        n_steps: int = 6,
        tau: float = 0.70,
        generator: torch.Generator | None = None,
        method: str = "midpoint",
        init_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, _ = h_kn.shape
        dev = h_kn.device
        # Valid knot element mask [B, L, 4]: EOS token (last valid index) uses only cols 0 (f0_b) and 2 (rms_b).
        el_mask = kn_mask[:, :, None].expand(B, L, 4).clone()
        eos_pos = (kn_mask.long().sum(dim=1) - 1).clamp_min(0)
        b_idx = torch.arange(B, device=dev)
        el_mask[b_idx, eos_pos, 1] = False
        el_mask[b_idx, eos_pos, 3] = False
        el_mask_f = el_mask.float()

        zeros = torch.zeros((B, L, 4), device=dev, dtype=torch.float32)
        if init_noise is not None:
            # Zero unused EOS slots BEFORE multiplying by tau so extreme finite inputs cannot yield Inf * 0 = NaN.
            y_raw = torch.where(el_mask, init_noise.to(device=dev, dtype=torch.float32), zeros)
            y = y_raw * float(tau)
        elif tau > 0.0:
            y = torch.where(el_mask, torch.randn((B, L, 4), device=dev, dtype=torch.float32, generator=generator) * float(tau), zeros)
        else:
            y = zeros.clone()
        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0 = torch.full((B,), float(s) * dt, device=dev, dtype=torch.float32)
            v0 = self.velocity(y, t0, h_kn, log_dur, base_std, kn_mask)
            if method == "midpoint":
                t_mid = torch.full((B,), (float(s) + 0.5) * dt, device=dev, dtype=torch.float32)
                y_mid = torch.where(el_mask, y + 0.5 * dt * v0, zeros)
                v_mid = self.velocity(y_mid, t_mid, h_kn, log_dur, base_std, kn_mask)
                y = torch.where(el_mask, y + dt * v_mid, zeros)
            else:
                y = torch.where(el_mask, y + dt * v0, zeros)
        return y


# ======================================================================================
# Arm B: Linear-Chain Categorical Pitch CRF (`PitchCRFHead`, Astra)
# ======================================================================================
class PitchCRFHead(nn.Module):
    """Exact 1D linear-chain categorical pitch CRF over 2N+1 knots + lightweight RMS head.

    - States: 65 bins covering delta_f0 in [-16.0, +16.0] st at 0.5 st spacing.
    - Transitions: banded step d in [-8, +8] bins (+-4.0 st per half-phone knot) with learned per-edge
      slope logits G_j(d) minus quadratic cliff penalty beyond +-2.0 st.
    - Trained via exact chain forward algorithm: log Z(S) - log Z(S - D).
    - Decoded via exact Viterbi MAP (tau=0) or exact Forward-Filtering Backward-Sampling (FFBS, tau>0).
    """

    N_STATES = 65
    STEP_MIN_ST = -16.0
    STEP_ST = 0.5
    MAX_DELTA_BINS = 8  # +-4.0 st per knot step

    def __init__(self, enc_dim: int = 192, head_dim: int = 128, dropout: float = 0.08):
        super().__init__()
        self.in_proj = nn.Linear(enc_dim + 1 + 2, head_dim, bias=False)
        self.blocks = nn.ModuleList([
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=1, dropout=dropout),
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=2, dropout=dropout),
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=4, dropout=dropout),
        ])
        self.norm = RMSNorm(head_dim)
        n_deltas = 2 * self.MAX_DELTA_BINS + 1  # 17
        # Predict 2 unary distributions (boundary, mid) + 2 transition slope distributions + 2 RMS knots
        self.unary_proj = nn.Linear(head_dim, 2 * self.N_STATES, bias=True)
        self.trans_proj = nn.Linear(head_dim, 2 * n_deltas, bias=True)
        self.rms_proj = nn.Linear(head_dim, 2, bias=True)

        grid = self.STEP_MIN_ST + self.STEP_ST * torch.arange(self.N_STATES, dtype=torch.float32)
        self.register_buffer("state_grid_st", grid, persistent=False)  # [65]
        # Precompute banded neighbor table: for current state m, prev state = m - d (d in -8..+8)
        deltas = torch.arange(-self.MAX_DELTA_BINS, self.MAX_DELTA_BINS + 1, dtype=torch.long)  # [17]
        m_idx = torch.arange(self.N_STATES, dtype=torch.long)[:, None]
        prev_idx = m_idx - deltas[None, :]  # [65, 17]
        self.register_buffer("prev_valid", (prev_idx >= 0) & (prev_idx < self.N_STATES), persistent=False)
        self.register_buffer("prev_idx", prev_idx.clamp(0, self.N_STATES - 1), persistent=False)
        d_st = deltas.float() * self.STEP_ST
        self.register_buffer("delta_st", d_st, persistent=False)  # [17]
        cliff = 0.5 * torch.clamp(d_st.abs() - 2.0, min=0.0) ** 2
        self.register_buffer("cliff_pen", cliff, persistent=False)  # [17]

    def forward_logits(
        self, h_kn: torch.Tensor, log_dur: torch.Tensor, base_std: torch.Tensor, kn_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(unary [B, L, 2, 65], trans [B, L, 2, 17], rms_pair [B, L, 2])`."""
        B, L, _ = h_kn.shape
        b_exp = base_std[:, None, :].expand(B, L, 2).to(h_kn.dtype)
        x = self.in_proj(torch.cat([h_kn, log_dur[:, :, None].to(h_kn.dtype), b_exp], dim=-1))
        m_cf = kn_mask[:, None, :].to(x.dtype)
        xcf = x.transpose(1, 2) * m_cf
        for blk in self.blocks:
            xcf = blk(xcf, m_cf)
        h = self.norm(xcf.transpose(1, 2))
        n_d = 2 * self.MAX_DELTA_BINS + 1
        u = self.unary_proj(h).float().view(B, L, 2, self.N_STATES)
        g = self.trans_proj(h).float().view(B, L, 2, n_d)
        r = self.rms_proj(h).float() * kn_mask[:, :, None].float()
        return u, g, r

    def _log_partition_batch(
        self,
        u_bk: torch.Tensor,
        g_bk: torch.Tensor,
        k_lens: torch.Tensor,
        d_unary: torch.Tensor | None = None,
        d_pair: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vectorized exact forward-algorithm log Z across batch `[B, K_max, 65]` -> `[B]`."""
        B, K_max, S = u_bk.shape
        dev = u_bk.device
        alpha = u_bk[:, 0] if d_unary is None else (u_bk[:, 0] - d_unary[:, 0])  # [B, 65]
        neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)
        pv = self.prev_valid[None, :, :]  # [1, 65, 17]
        pi = self.prev_idx                # [65, 17]
        cliff = self.cliff_pen[None, None, :]  # [1, 1, 17]
        for j in range(1, K_max):
            active = (j < k_lens)[:, None]  # [B, 1]
            edge = g_bk[:, j - 1, None, :] - cliff  # [B, 1, 17]
            if d_pair is not None:
                edge = edge - d_pair[:, j - 1, None, :]
            # Gather alpha[:, pi] -> [B, 65, 17]
            cand = torch.where(pv, alpha[:, pi] + edge, neg_inf)
            u_j = u_bk[:, j] if d_unary is None else (u_bk[:, j] - d_unary[:, j])
            alpha_next = torch.logsumexp(cand, dim=-1) + u_j
            alpha = torch.where(active, alpha_next, alpha)
        return torch.logsumexp(alpha, dim=-1)

    def crf_loss(
        self,
        unary: torch.Tensor,
        trans: torch.Tensor,
        y_f0_st_pair: torch.Tensor,
        w_f0_pair: torch.Tensor,
        ac_lens: torch.Tensor,
        has_pitch: torch.Tensor,
    ) -> torch.Tensor:
        """Exact vectorized `[log Z(S) - log Z(S - D)] / sum(w)` over batch."""
        B, L, _, S = unary.shape
        dev = unary.device
        N_max = L - 1
        K_max = 2 * N_max + 1
        n_d = trans.shape[-1]

        u_bk = unary.new_zeros((B, K_max, S))
        g_bk = trans.new_zeros((B, K_max - 1, n_d))
        y_bk = y_f0_st_pair.new_zeros((B, K_max))
        w_bk = w_f0_pair.new_zeros((B, K_max))
        k_lens = 2 * ac_lens + 1

        u_bk[:, : 2 * N_max] = unary[:, :N_max].reshape(B, 2 * N_max, S)
        g_bk[:, : 2 * N_max] = trans[:, :N_max].reshape(B, 2 * N_max, n_d)
        y_bk[:, : 2 * N_max] = y_f0_st_pair[:, :N_max].reshape(B, 2 * N_max)
        w_bk[:, : 2 * N_max] = w_f0_pair[:, :N_max].reshape(B, 2 * N_max)
        # Place each utterance's EOS boundary at exact index 2*N_b
        b_idx = torch.arange(B, device=dev)
        eos_k = 2 * ac_lens
        u_bk[b_idx, eos_k] = unary[b_idx, ac_lens, 0]
        y_bk[b_idx, eos_k] = y_f0_st_pair[b_idx, ac_lens, 0]
        w_bk[b_idx, eos_k] = w_f0_pair[b_idx, ac_lens, 0]

        k_pos = torch.arange(K_max, device=dev)[None, :]
        k_valid = k_pos < k_lens[:, None]
        w_eff = torch.where(k_valid, w_bk.clamp_min(0.05), torch.zeros_like(w_bk))

        err_u = (self.state_grid_st[None, None, :] - y_bk[:, :, None]).abs()
        huber_u = torch.where(err_u <= 1.0, 0.5 * err_u * err_u, err_u - 0.5)
        d_unary = w_eff[:, :, None] * huber_u

        dy_gt = y_bk[:, 1:] - y_bk[:, :-1]
        err_p = (self.delta_st[None, None, :] - dy_gt[:, :, None]).abs()
        huber_p = torch.where(err_p <= 0.5, err_p * err_p, err_p - 0.25)
        w_p = torch.minimum(w_eff[:, :-1], w_eff[:, 1:])
        d_pair = 0.5 * w_p[:, :, None] * huber_p

        log_z = self._log_partition_batch(u_bk, g_bk, k_lens)
        log_zd = self._log_partition_batch(u_bk, g_bk, k_lens, d_unary=d_unary, d_pair=d_pair)
        per_utt = (log_z - log_zd).clamp_min(0.0) / w_eff.sum(dim=-1).clamp_min(1.0)
        if has_pitch.any():
            return per_utt[has_pitch].mean()
        return unary.sum() * 0.0

    @torch.inference_mode()
    def decode_one(
        self,
        unary_b: torch.Tensor,
        trans_b: torch.Tensor,
        N: int,
        tau: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> np.ndarray:
        """Decode exact Viterbi MAP (tau=0) or exact FFBS (tau>0) -> `[2N+1]` delta_f0_st in semitones."""
        K = 2 * N + 1
        u_k = torch.cat([unary_b[:N].reshape(2 * N, self.N_STATES), unary_b[N : N + 1, 0]], dim=0)
        g_k = trans_b[:N].reshape(2 * N, -1)
        neg_inf = torch.tensor(-1e9, device=u_k.device, dtype=torch.float32)

        if tau <= 0.0:
            # Exact Viterbi MAP
            dp = torch.empty((K, self.N_STATES), device=u_k.device, dtype=torch.float32)
            bt = torch.empty((K, self.N_STATES), device=u_k.device, dtype=torch.int64)
            dp[0] = u_k[0]
            for j in range(1, K):
                edge = g_k[j - 1] - self.cliff_pen
                cand = torch.where(self.prev_valid, dp[j - 1][self.prev_idx] + edge[None, :], neg_inf)
                best_v, best_d = cand.max(dim=-1)
                dp[j] = best_v + u_k[j]
                bt[j] = self.prev_idx[torch.arange(self.N_STATES, device=u_k.device), best_d]
            idx = int(dp[-1].argmax().item())
            bt_cpu = bt.cpu().numpy()
            path = np.empty(K, dtype=np.int64)
            path[-1] = idx
            for j in range(K - 2, -1, -1):
                idx = int(bt_cpu[j + 1, idx])
                path[j] = idx
            return self.state_grid_st[path].cpu().numpy()

        # Exact Forward-Filtering Backward-Sampling (FFBS) at temperature tau
        inv_t = 1.0 / float(tau)
        alpha = torch.empty((K, self.N_STATES), device=u_k.device, dtype=torch.float32)
        alpha[0] = u_k[0] * inv_t
        for j in range(1, K):
            edge = (g_k[j - 1] - self.cliff_pen) * inv_t
            cand = torch.where(self.prev_valid, alpha[j - 1][self.prev_idx] + edge[None, :], neg_inf)
            alpha[j] = torch.logsumexp(cand, dim=-1) + u_k[j] * inv_t

        probs_end = torch.softmax(alpha[-1], dim=-1)
        idx = int(torch.multinomial(probs_end, 1, generator=generator).item())
        path = np.empty(K, dtype=np.int64)
        path[-1] = idx
        for j in range(K - 2, -1, -1):
            edge = (g_k[j] - self.cliff_pen) * inv_t
            p_idx = self.prev_idx[idx]
            valid = self.prev_valid[idx]
            logits = torch.where(valid, alpha[j][p_idx] + edge, neg_inf)
            probs = torch.softmax(logits, dim=-1)
            d_pick = int(torch.multinomial(probs, 1, generator=generator).item())
            idx = int(p_idx[d_pick].item())
            path[j] = idx
        return self.state_grid_st[path].cpu().numpy()


# ======================================================================================
# Arm C: Bounded Leaky-Integrated Slope Gaussian (`LeakySlopeHead`, Muse)
# ======================================================================================
class LeakySlopeHead(nn.Module):
    """Bounded leaky-integrated slope Gaussian (`a_j = lam * a_{j-1} + clamp(d_hat_j + tau*sig_j*eps, +-2.5)`)."""

    LEAK = 0.90
    MAX_SLOPE_ST = 2.50

    def __init__(self, enc_dim: int = 192, head_dim: int = 128, dropout: float = 0.08):
        super().__init__()
        self.in_proj = nn.Linear(enc_dim + 1 + 2, head_dim, bias=False)
        self.blocks = nn.ModuleList([
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=1, dropout=dropout),
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=2, dropout=dropout),
            SymmetricConvNeXtBlock(head_dim, head_dim * 2, kernel_size=5, dilation=4, dropout=dropout),
        ])
        self.norm = RMSNorm(head_dim)
        # Per acoustic token: 2 slope means, 2 slope log-sigmas, 1 init offset (used at pos 0), 2 RMS knots = 7
        self.out_proj = nn.Linear(head_dim, 7, bias=True)

    def forward_params(
        self, h_kn: torch.Tensor, log_dur: torch.Tensor, base_std: torch.Tensor, kn_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = h_kn.shape
        b_exp = base_std[:, None, :].expand(B, L, 2).to(h_kn.dtype)
        x = self.in_proj(torch.cat([h_kn, log_dur[:, :, None].to(h_kn.dtype), b_exp], dim=-1))
        m_cf = kn_mask[:, None, :].to(x.dtype)
        xcf = x.transpose(1, 2) * m_cf
        for blk in self.blocks:
            xcf = blk(xcf, m_cf)
        out = self.out_proj(self.norm(xcf.transpose(1, 2))).float()
        d_hat = self.MAX_SLOPE_ST * torch.tanh(out[:, :, 0:2])
        sigma = 0.05 + 1.95 * torch.sigmoid(out[:, :, 2:4])
        a0 = 6.0 * torch.tanh(out[:, 0, 4])  # [B] initial offset in st
        rms_pair = out[:, :, 5:7] * kn_mask[:, :, None].float()
        return d_hat, sigma, a0, rms_pair

    def integrate_one(
        self,
        d_hat_k: torch.Tensor,
        sigma_k: torch.Tensor,
        a0: torch.Tensor,
        tau: float = 0.0,
        rho: float = 0.50,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate `2N` slope steps from `a0` -> `[2N+1]` delta_f0_st in semitones."""
        M = d_hat_k.shape[0]
        dev = d_hat_k.device
        if tau > 0.0:
            raw = torch.randn((M,), device=dev, dtype=torch.float32, generator=generator)
            # Stationary AR(1) innovations with variance 1
            scale_in = math.sqrt(max(1.0 - rho * rho, 1e-6))
            eps_list = []
            e_prev = raw.new_zeros(())
            for j in range(M):
                e_prev = rho * e_prev + scale_in * raw[j]
                eps_list.append(e_prev)
            eps = torch.stack(eps_list, dim=0)
            step = torch.clamp(d_hat_k + float(tau) * sigma_k * eps, -self.MAX_SLOPE_ST, self.MAX_SLOPE_ST)
        else:
            step = d_hat_k
        vals = [a0]
        cur = a0
        for j in range(M):
            cur = self.LEAK * cur + step[j]
            vals.append(cur)
        return torch.stack(vals, dim=0)


# ======================================================================================
# Unified `PhonePlannerV7` Wrapper
# ======================================================================================
class PhonePlannerV7(nn.Module):
    def __init__(
        self,
        head_type: str = "flow",
        dim: int = 192,
        expansion: int = 512,
        side_dim: int = SIDE_FEAT_DIM_V7,
        flow_dim: int = 128,
        dropout: float = 0.10,
    ):
        super().__init__()
        if head_type not in ("det", "flow", "crf", "slope"):
            raise ValueError(f"Unsupported head_type: {head_type!r}")
        self.head_type = head_type
        self.dim = dim
        self.expansion = expansion
        self.side_dim = side_dim
        self.flow_dim = flow_dim
        heads = max(2, dim // 32)

        self.emb = nn.Embedding(VOCAB_SIZE, dim, padding_idx=0)
        self.pclass_emb = nn.Embedding(NUM_PHONE_CLASSES, dim, padding_idx=0)
        self.side_proj = nn.Linear(side_dim, dim, bias=False)

        self.conv0 = SymmetricConvNeXtBlock(dim, expansion, kernel_size=5, dilation=1, dropout=dropout)
        self.conv1 = SymmetricConvNeXtBlock(dim, expansion, kernel_size=5, dilation=2, dropout=dropout)
        self.attn0 = RoPEAttentionBlock(dim, heads=heads, expansion=expansion, dropout=dropout)
        self.conv2 = SymmetricConvNeXtBlock(dim, expansion, kernel_size=5, dilation=4, dropout=dropout)
        self.attn1 = RoPEAttentionBlock(dim, heads=heads, expansion=expansion, dropout=dropout)
        self.final_norm = RMSNorm(dim)

        # Duration head
        self.dur_fc1 = nn.Linear(dim, dim, bias=False)
        self.dur_drop = nn.Dropout(dropout)
        self.dur_proj = nn.Linear(dim, MAX_DURATION, bias=False)
        self.register_buffer("dur_values", torch.arange(1, MAX_DURATION + 1, dtype=torch.float32), persistent=False)
        self.register_buffer("log_dur_values", torch.log(torch.arange(1, MAX_DURATION + 1, dtype=torch.float32)), persistent=False)

        # Phrase baseline head ([mu_f0, rmed] + bounded duration rates)
        self.phrase_head = PhraseBaselineHeadV7(dim, dropout=dropout)

        # Shared-boundary 3-knot voicing head on acoustic phones (~is_stress)
        self.v_fc1 = nn.Linear(dim + 2, dim, bias=False)
        self.v_drop = nn.Dropout(dropout)
        self.v_proj = nn.Linear(dim, 3, bias=True)

        # EOS boundary token embedding for the trailing knot (2N+1)
        self.eos_emb = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.eos_emb, std=0.02)

        # Competing prosody head
        if head_type == "det":
            self.prosody_head = DetProsodyHead(enc_dim=dim, head_dim=flow_dim, dropout=dropout)
        elif head_type == "flow":
            self.prosody_head = ProsodyFlowHead(enc_dim=dim, flow_dim=flow_dim)
        elif head_type == "crf":
            self.prosody_head = PitchCRFHead(enc_dim=dim, head_dim=flow_dim, dropout=dropout)
        else:
            self.prosody_head = LeakySlopeHead(enc_dim=dim, head_dim=flow_dim, dropout=dropout)

        # Corpus normalization stats & soft safety rail
        self.register_buffer("mu_mean", torch.tensor(22.5, dtype=torch.float32))
        self.register_buffer("mu_std", torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("rmed_mean", torch.tensor(-3.5, dtype=torch.float32))
        self.register_buffer("rmed_std", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("local_rms_mean", torch.tensor(-3.60, dtype=torch.float32))
        self.register_buffer("local_rms_std", torch.tensor(1.47, dtype=torch.float32))
        self.register_buffer("f0_rail_center", torch.tensor(22.5, dtype=torch.float32))
        self.register_buffer("f0_rail_half", torch.tensor(13.5, dtype=torch.float32))

    def set_stats(self, stats: dict):
        self.mu_mean.fill_(float(stats["mu_mean"]))
        self.mu_std.fill_(float(stats["mu_std"]))
        self.rmed_mean.fill_(float(stats["rmed_mean"]))
        self.rmed_std.fill_(float(stats["rmed_std"]))
        if "local_rms_mean" in stats:
            self.local_rms_mean.fill_(float(stats["local_rms_mean"]))
        if "local_rms_std" in stats:
            self.local_rms_std.fill_(float(stats["local_rms_std"]))
        lo = float(stats.get("f0_p001_st", 11.5)) - 1.5
        hi = float(stats.get("f0_p999_st", 34.5)) + 1.5
        self.f0_rail_center.fill_(0.5 * (lo + hi))
        self.f0_rail_half.fill_(max(0.5 * (hi - lo), 8.0))

    def soft_rail_f0_st(self, f0_st: np.ndarray) -> tuple[np.ndarray, float]:
        """Smooth tanh safety rail around corpus [p0.1-1.5, p99.9+1.5] st; returns (clamped, rail_fire_frac)."""
        c = float(self.f0_rail_center.item())
        h = float(self.f0_rail_half.item())
        f = np.asarray(f0_st, dtype=np.float32)
        fired = np.abs(f - c) > (0.95 * h)
        # Identity inside +-0.85*h, smooth tanh saturation beyond
        knee = 0.85 * h
        rem = h - knee
        d = f - c
        out = np.where(
            np.abs(d) <= knee,
            f,
            c + np.sign(d) * (knee + rem * np.tanh((np.abs(d) - knee) / max(rem, 1e-4))),
        )
        out = np.clip(out, COMB_ST_MIN, COMB_ST_MAX).astype(np.float32)
        return out, float(fired.mean()) if len(fired) > 0 else 0.0

    def encode_context(
        self,
        phones: torch.Tensor,
        pclass: torch.Tensor,
        side_feats: torch.Tensor,
        phone_mask: torch.Tensor,
        phone_lens: torch.Tensor,
        is_stress: torch.Tensor,
        is_sep: torch.Tensor,
    ) -> dict:
        m = phone_mask[:, :, None].to(self.emb.weight.dtype)
        m_cf = phone_mask[:, None, :].to(self.emb.weight.dtype)
        sf = side_feats[:, :, : self.side_dim].to(self.emb.weight.dtype)
        x = (self.emb(phones) + self.pclass_emb(pclass) + self.side_proj(sf)) * m

        xcf = self.conv1(self.conv0(x.transpose(1, 2), m_cf), m_cf)
        x = self.attn0(xcf.transpose(1, 2), phone_mask)
        xcf = self.conv2(x.transpose(1, 2), m_cf)
        x = self.attn1(xcf.transpose(1, 2), phone_mask)
        h_phone = self.final_norm(x) * m

        dur_h = self.dur_drop(F.silu(self.dur_fc1(h_phone))) * m
        dur_logits = self.dur_proj(dur_h).float()
        probs = torch.softmax(dur_logits, dim=-1)
        arith_dur = (probs * self.dur_values[None, None, :]).sum(dim=-1)
        geo_dur = torch.exp((probs * self.log_dur_values[None, None, :]).sum(dim=-1))
        plain_sp = is_plain_space_phone_torch(phones)
        pause_sep = is_pause_sep_phone_torch(phones)
        exp_dur = torch.where(plain_sp, geo_dur, arith_dur)
        exp_dur = torch.where(is_stress, torch.ones_like(exp_dur), exp_dur) * phone_mask.float()

        pb = self.phrase_head(h_phone, exp_dur, phone_mask, phone_lens, is_stress, pause_sep, side_feats)
        return dict(
            h_phone=h_phone,
            dur_logits=dur_logits,
            exp_dur=exp_dur,
            is_plain_space=plain_sp,
            is_pause_sep=pause_sep,
            **pb,
        )

    def gather_acoustic_with_eos(
        self,
        h_phone: torch.Tensor,
        ac_idx: torch.Tensor,
        ac_mask: torch.Tensor,
        ac_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather acoustic phones `[B, N, D]` and append 1 EOS boundary token -> `(h_ac [B, N, D], h_kn [B, N+1, D])`."""
        B, N_max = ac_idx.shape
        D = h_phone.shape[-1]
        h_ac = torch.gather(h_phone, 1, ac_idx.unsqueeze(-1).expand(B, N_max, D)) * ac_mask[:, :, None].to(h_phone.dtype)

        h_kn = h_phone.new_zeros((B, N_max + 1, D))
        h_kn[:, :N_max] = h_ac
        eos_pos = ac_lens.clamp_max(N_max)
        last_ac = (ac_lens - 1).clamp_min(0)
        last_h = h_ac[torch.arange(B, device=h_phone.device), last_ac]
        h_kn[torch.arange(B, device=h_phone.device), eos_pos] = last_h + self.eos_emb.to(h_phone.dtype)
        return h_ac, h_kn

    def decode_voicing_knots(self, h_ac: torch.Tensor, base_std: torch.Tensor, ac_mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = h_ac.shape
        b_exp = base_std[:, None, :].expand(B, N, 2).to(h_ac.dtype)
        vh = self.v_drop(F.silu(self.v_fc1(torch.cat([h_ac, b_exp], dim=-1)))) * ac_mask[:, :, None].to(h_ac.dtype)
        return self.v_proj(vh).float()

    def param_count_report(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        head_p = sum(p.numel() for p in self.prosody_head.parameters())
        w8_b, fp16_b, fp32_b = 0, 0, 0
        for name, p in self.named_parameters():
            n = p.numel()
            if p.ndim == 1:
                fp32_b += n * 4
            elif p.ndim >= 2 and n >= 16384 and "emb" not in name and "dwconv" not in name:
                w8_b += n + p.shape[0] * 4
            else:
                fp16_b += n * 2
        return dict(
            total_params=tot,
            head_params=head_p,
            w8_mb=round((w8_b + fp16_b + fp32_b) / 1e6, 3),
            fp16_mb=round(tot * 2 / 1e6, 3),
        )

    @torch.inference_mode()
    def plan_utterance(
        self,
        phones: np.ndarray,
        pclass: np.ndarray,
        side_feats_22: np.ndarray,
        is_stress: np.ndarray,
        oracle_durations: np.ndarray | None = None,
        seed: int = 42,
        base_temp: float = 0.0,
        prosody_temp: float = 0.70,
        flow_steps: int = 6,
        speed: float = 1.0,
        base_eps: np.ndarray | None = None,
        flow_y0: np.ndarray | None = None,
        device: torch.device | str | None = None,
    ) -> dict:
        """Plan one utterance end-to-end (durations, v_hard, f0_st, log_rms) with ZERO quantile stretching."""
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        phones_np = np.asarray(phones, dtype=np.int64)
        pclass_np = np.asarray(pclass, dtype=np.int64)
        stress_np = np.asarray(is_stress, dtype=np.bool_)
        sep_np = is_separator_phone(phones_np)
        P = len(phones_np)

        p_t = torch.from_numpy(phones_np)[None].to(dev)
        pc_t = torch.from_numpy(pclass_np)[None].to(dev)
        s_t = torch.from_numpy(np.asarray(side_feats_22, dtype=np.float32))[None].to(dev)
        pm_t = torch.ones((1, P), dtype=torch.bool, device=dev)
        pl_t = torch.tensor([P], dtype=torch.long, device=dev)
        st_t = torch.from_numpy(stress_np)[None].to(dev)
        sp_t = torch.from_numpy(sep_np)[None].to(dev)

        ctx = self.encode_context(p_t, pc_t, s_t, pm_t, pl_t, st_t, sp_t)
        pause_sep_np = is_pause_sep_phone_np(phones_np)
        if oracle_durations is not None:
            durations = np.asarray(oracle_durations, dtype=np.int64)
        else:
            e_lex_pred = float(ctx["e_lex_pred"][0].item())
            e_sep_pred = float(ctx["e_sep_pred"][0].item())
            if abs(float(speed) - 1.0) > 1e-4:
                cap_d = float(MAX_DURATION - 1)
                sp = max(0.5, min(2.5, float(speed)))
                n_lex = int(np.sum((~stress_np) & (~pause_sep_np)))
                n_sep = int(np.sum((~stress_np) & pause_sep_np))
                max_lex = cap_d * n_lex
                max_sep = cap_d * n_sep
                base_e_lex_int = int(min(max(round(e_lex_pred), 0), max_lex))
                base_e_sep_int = int(min(max(round(e_sep_pred), 0), max_sep))
                base_total = P + base_e_lex_int + base_e_sep_int
                n_stress = max(0, P - n_lex - n_sep)
                base_lex_tot = n_lex + e_lex_pred
                base_sep_tot = n_sep + e_sep_pred
                base_var = base_lex_tot + base_sep_tot
                target_var = max(float(n_lex + n_sep), float(base_total) / sp - float(n_stress))
                scale = (target_var / base_var) if base_var > 0.0 else 1.0
                if sp > 1.0 and n_sep > 0 and base_sep_tot > 0.0:
                    sep_scale = scale * math.sqrt(scale)
                    min_sep_tot = max(float(n_sep), target_var - (float(n_lex) + max_lex))
                    max_sep_tot = min(float(n_sep) + max_sep, target_var - float(n_lex))
                    target_sep_tot = min(max(base_sep_tot * sep_scale, min_sep_tot), max(max_sep_tot, min_sep_tot))
                    e_sep = min(max(target_sep_tot - float(n_sep), 0.0), max_sep)
                    rem_lex_tot = max(float(n_lex), target_var - (float(n_sep) + e_sep))
                    e_lex = min(max(rem_lex_tot - float(n_lex), 0.0), max_lex)
                else:
                    e_lex = min(max(base_lex_tot * scale - float(n_lex), 0.0), max_lex)
                    e_sep = min(max(base_sep_tot * scale - float(n_sep), 0.0), max_sep)
            else:
                e_lex, e_sep = e_lex_pred, e_sep_pred
            durations = allocate_group_bounded_durations(
                ctx["exp_dur"][0].cpu().numpy(),
                stress_np,
                pause_sep_np,
                e_lex_raw=e_lex,
                e_sep_raw=e_sep,
            )
        T = int(durations.sum())

        if base_eps is not None and base_temp > 0.0:
            eps_b = torch.from_numpy(np.asarray(base_eps, dtype=np.float32)).view(1, 2).to(dev) * float(base_temp)
            base_std = ctx["base_mean"] + torch.bmm(ctx["base_L"], eps_b.unsqueeze(-1)).squeeze(-1)
        else:
            gen_b = torch.Generator(device=dev).manual_seed((seed ^ 0x51A7E301) & 0x7FFFFFFF)
            base_std = self.phrase_head.sample_baseline(ctx["base_mean"], ctx["base_L"], temperature=base_temp, generator=gen_b)
        mu_f0 = float(base_std[0, 0].item() * self.mu_std.item() + self.mu_mean.item())
        rmed = float(base_std[0, 1].item() * self.rmed_std.item() + self.rmed_mean.item())

        ac_idx_np, starts, ends = build_acoustic_knot_spans(phones_np, durations)
        N = len(ac_idx_np)
        ac_span_dur = np.round(ends - starts).astype(np.int64)
        ac_idx_t = torch.from_numpy(ac_idx_np)[None].to(dev)
        ac_mask_t = torch.ones((1, N), dtype=torch.bool, device=dev)
        ac_lens_t = torch.tensor([N], dtype=torch.long, device=dev)
        kn_mask_t = torch.ones((1, N + 1), dtype=torch.bool, device=dev)

        h_ac, h_kn = self.gather_acoustic_with_eos(ctx["h_phone"], ac_idx_t, ac_mask_t, ac_lens_t)
        # Voicing over acoustic spans (stress token frames interpolate smoothly!)
        v_knots = self.decode_voicing_knots(h_ac, base_std, ac_mask_t)
        a_fidx_np, a_tim_np = build_frame_expansion_indices(ac_span_dur)
        v_logits = interpolate_voicing_logits_to_frames(
            v_knots,
            torch.from_numpy(a_fidx_np)[None].to(dev),
            torch.from_numpy(a_tim_np[:, 0])[None].to(dev),
            phone_mask=ac_mask_t,
        )[0].cpu().numpy()
        v_hard_bool = apply_voicing_morphology_np(v_logits > 0.0, min_voiced_run=2, max_uv_gap=2)
        v_hard_np = v_hard_bool.astype(np.float32)

        # Log span duration conditioning
        ld_np = np.zeros((1, N + 1), dtype=np.float32)
        ld_np[0, :N] = np.log(np.maximum(ac_span_dur.astype(np.float32), 1.0)) / math.log(64.0)
        ld_t = torch.from_numpy(ld_np).to(dev)

        gen_p = torch.Generator(device=dev).manual_seed((seed ^ 0x51A7E309) & 0x7FFFFFFF)
        if self.head_type == "det":
            y_hat = self.prosody_head(h_kn, ld_t, base_std, kn_mask_t)[0].cpu().numpy()
            k_f0_delta = np.concatenate([y_hat[:N, 0:2].reshape(-1), y_hat[N : N + 1, 0]]) * F0_KNOT_SCALE_ST
            k_rms_delta = np.concatenate([y_hat[:N, 2:4].reshape(-1), y_hat[N : N + 1, 2]]) * RMS_KNOT_SCALE
        elif self.head_type == "flow":
            init_n = torch.from_numpy(np.asarray(flow_y0, dtype=np.float32))[None] if flow_y0 is not None else None
            y_hat = self.prosody_head.sample(
                h_kn, ld_t, base_std, kn_mask_t, n_steps=flow_steps, tau=prosody_temp, generator=gen_p, init_noise=init_n
            )[0].cpu().numpy()
            k_f0_delta = np.concatenate([y_hat[:N, 0:2].reshape(-1), y_hat[N : N + 1, 0]]) * F0_KNOT_SCALE_ST
            k_rms_delta = np.concatenate([y_hat[:N, 2:4].reshape(-1), y_hat[N : N + 1, 2]]) * RMS_KNOT_SCALE
        elif self.head_type == "crf":
            u_log, g_log, r_pair = self.prosody_head.forward_logits(h_kn, ld_t, base_std, kn_mask_t)
            k_f0_delta = self.prosody_head.decode_one(u_log[0], g_log[0], N, tau=prosody_temp, generator=gen_p)
            rp = r_pair[0].cpu().numpy()
            k_rms_delta = np.concatenate([rp[:N].reshape(-1), rp[N : N + 1, 0]]) * RMS_KNOT_SCALE
        else:
            d_hat, sigma, a0, r_pair = self.prosody_head.forward_params(h_kn, ld_t, base_std, kn_mask_t)
            k_f0_delta = self.prosody_head.integrate_one(
                d_hat[0, :N].reshape(2 * N), sigma[0, :N].reshape(2 * N), a0[0], tau=prosody_temp, generator=gen_p
            ).cpu().numpy()
            rp = r_pair[0].cpu().numpy()
            k_rms_delta = np.concatenate([rp[:N].reshape(-1), rp[N : N + 1, 0]]) * RMS_KNOT_SCALE

        k_f0_abs = mu_f0 + k_f0_delta
        k_rms_abs = rmed + k_rms_delta
        f0_cont = render_shared_knots_np(k_f0_abs, phones_np, durations, smooth=True)
        f0_railed, rail_frac = self.soft_rail_f0_st(f0_cont)
        f0_st_frame = np.where(v_hard_bool, f0_railed, np.float32(0.0))
        log_rms_frame = render_shared_knots_np(k_rms_abs, phones_np, durations, smooth=True)

        return dict(
            durations=durations,
            v_hard_frame=v_hard_np,
            f0_st_frame=f0_st_frame,
            f0_cont_frame=f0_railed,
            log_rms_frame=log_rms_frame,
            local_rms_mean=float(self.local_rms_mean.item()),
            local_rms_std=float(self.local_rms_std.item()),
            mu_f0=mu_f0,
            rail_frac=rail_frac,
        )
