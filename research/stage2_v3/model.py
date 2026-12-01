"""Stage 2 v3 Model: Decoupled Standalone RoPE PhonePlannerV3 + AcousticPhoneAdapter + 1-Pass Strictly Causal Source-Filter AcousticGeneratorV3 (100-bin Slaney Comb + Causal 2D FreqPost).

Zero per-frame acoustic noise anywhere in the generator — popping is impossible by construction.
All frame-rate modules are strictly causal and stream chunk-by-chunk with <= 1e-5 parity vs full pass.
"""
import copy
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .features import (
    COMB_N_ENTRIES,
    COMB_STEPS_PER_ST,
    COMB_ST_MIN,
    MAX_DURATION,
    MIN_F0_SPAN_ST,
    N_MELS,
    SIDE_FEAT_DIM,
    VOCAB_SIZE,
    allocate_group_bounded_durations,
    build_frame_expansion_indices,
    build_slaney_harmonic_comb_tables,
    close_1frame_voicing_gaps_np,
    derive_half_phone_voicing_mask_np,
    interpolate_f0_knots_continuous_np,
    interpolate_voicing_logits_to_frames,
    is_separator_phone,
    rescale_pitch_contour_to_frames,
    unstandardize_for_v4,
)

PITCH_RANK = 4


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, channel_first: bool = False):
        super().__init__()
        self.eps = eps
        self.channel_first = channel_first
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.channel_first:
            rms = torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + self.eps)
            return (x.float() * rms).to(x.dtype) * self.weight[None, :, None]
        rms = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class RMSNorm2d(nn.Module):
    """Pointwise channel RMSNorm for [B, C, F, T] tensors (strictly causal in time and local in freq)."""

    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight[None, :, None, None]


class CausalDepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, dilation=dilation, groups=channels, bias=False
        )

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if state is None:
            x_pad = F.pad(x, (self.left_pad, 0))
            return self.conv(x_pad), None
        x_cat = torch.cat([state, x], dim=-1)
        y = self.conv(x_cat)
        new_state = x_cat[:, :, -self.left_pad :].contiguous() if self.left_pad > 0 else state
        return y, new_state

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros((batch_size, self.channels, self.left_pad), device=device, dtype=dtype)


class SymmetricConvNeXtBlock(nn.Module):
    def __init__(self, dim: int = 128, expansion: int = 384, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.10):
        super().__init__()
        self.norm = RMSNorm(dim, channel_first=True)
        pad = ((kernel_size - 1) * dilation) // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim, bias=False)
        self.pw1 = nn.Conv1d(dim, expansion, 1, bias=False)
        self.pw2 = nn.Conv1d(expansion, dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) * mask
        h = self.dwconv(h) * mask
        h = self.pw2(F.silu(self.pw1(h)))
        return (x + self.drop(h)) * mask


def _apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    P = q.shape[2]
    Dh = q.shape[3]
    half = Dh // 2
    pos = torch.arange(P, device=q.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    ang = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(ang)[None, None, :, :].to(q.dtype)
    sin = torch.sin(ang)[None, None, :, :].to(q.dtype)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return _rot(q), _rot(k)


class RoPEAttentionBlock(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, expansion: int = 384, dropout: float = 0.10):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ff1 = nn.Linear(dim, expansion, bias=False)
        self.ff2 = nn.Linear(expansion, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, phone_mask: torch.Tensor) -> torch.Tensor:
        B, P, D = x.shape
        m = phone_mask[:, :, None].to(x.dtype)
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, P, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = _apply_rope(q, k)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        key_mask = phone_mask[:, None, None, :]
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, P, D)
        x = (x + self.drop(self.out_proj(ctx))) * m

        h2 = self.norm2(x)
        x = (x + self.drop(self.ff2(F.silu(self.ff1(h2))))) * m
        return x


class ContextualPhraseAndBudgetHeadV3(nn.Module):
    """Additive + bounded-rate group budget head (rate in [0.80, 1.25]) + 3D Cholesky phrase style."""

    RATE_LOG_BOUND = math.log(1.25)

    def __init__(self, dim: int = 128, dropout: float = 0.10):
        super().__init__()
        self.fc1 = nn.Linear(2 * dim + 4, 64, bias=False)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, 11, bias=False)  # 2 bounded group rate scales + 3 style mean + 6 lower-tri Cholesky
        self.register_buffer("tril_rows", torch.tril_indices(3, 3)[0], persistent=False)
        self.register_buffer("tril_cols", torch.tril_indices(3, 3)[1], persistent=False)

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
        out = self.fc2(self.drop(F.silu(self.fc1(inp)))).float()  # [B, 11] in FP32

        sep_m = (phone_mask & (~is_stress) & is_sep).float()
        lex_m = (phone_mask & (~is_stress) & (~is_sep)).float()
        cap = float(MAX_DURATION - 1)
        excess = (exp_dur.float() - 1.0).clamp_min(0.0)
        e_lex_base = (excess * lex_m).sum(dim=1)
        e_sep_base = (excess * sep_m).sum(dim=1)
        max_lex = cap * lex_m.sum(dim=1)
        max_sep = cap * sep_m.sum(dim=1)

        rate_lex = torch.exp(self.RATE_LOG_BOUND * torch.tanh(out[:, 0]))
        rate_sep = torch.exp(self.RATE_LOG_BOUND * torch.tanh(out[:, 1]))
        e_lex_pred = torch.minimum(rate_lex * e_lex_base, max_lex)
        e_sep_pred = torch.minimum(rate_sep * e_sep_base, max_sep)
        dur_extra_pred = e_lex_pred + e_sep_pred

        style_mean = out[:, 2:5]
        raw_l = out[:, 5:11]
        L = torch.zeros((B, 3, 3), device=h_phone.device, dtype=torch.float32)
        L[:, self.tril_rows, self.tril_cols] = raw_l
        diag_idx = torch.arange(3, device=h_phone.device)
        L[:, diag_idx, diag_idx] = F.softplus(L[:, diag_idx, diag_idx]) + 0.05
        return dict(
            e_lex_pred=e_lex_pred,
            e_sep_pred=e_sep_pred,
            dur_extra_pred=dur_extra_pred,
            rate_lex=rate_lex,
            rate_sep=rate_sep,
            style_mean=style_mean,
            style_L=L,
        )

    def sample_style(
        self, mean: torch.Tensor, L: torch.Tensor, temperature: float = 0.35, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        if temperature <= 0.0:
            return mean
        eps = torch.randn(mean.shape, device=mean.device, dtype=torch.float32, generator=generator) * float(temperature)
        return mean + torch.bmm(L, eps.unsqueeze(-1)).squeeze(-1)


class PhonePlannerV3(nn.Module):
    """Standalone RoPE phone planner with split duration vs prosody trunks, additive+bounded-rate budget, and shared-boundary continuous voicing."""

    LOCAL_OUT_DIM = 3 + 2 + 2 * (1 + PITCH_RANK + 1)  # 17

    def __init__(self, dim: int = 128, expansion: int = 384, dropout: float = 0.10):
        super().__init__()
        self.dim = dim
        self.emb = nn.Embedding(VOCAB_SIZE, dim, padding_idx=0)
        self.side_proj = nn.Linear(SIDE_FEAT_DIM, dim, bias=False)
        self.conv_blocks = nn.ModuleList(
            [SymmetricConvNeXtBlock(dim, expansion, kernel_size=5, dilation=d, dropout=dropout) for d in (1, 2)]
        )
        self.attn_blocks = nn.ModuleList(
            [RoPEAttentionBlock(dim, heads=4, expansion=expansion, dropout=dropout) for _ in range(2)]
        )
        self.final_norm = RMSNorm(dim)

        # Split duration vs prosody trunks so duration never competes with prosody!
        self.dur_fc1 = nn.Linear(dim, dim, bias=False)
        self.dur_drop = nn.Dropout(dropout)
        self.dur_proj = nn.Linear(dim, MAX_DURATION, bias=False)
        self.register_buffer("dur_values", torch.arange(1, MAX_DURATION + 1, dtype=torch.float32), persistent=False)

        self.phrase_budget_head = ContextualPhraseAndBudgetHeadV3(dim, dropout=dropout)

        self.pros_fc1 = nn.Linear(dim, dim, bias=False)
        self.style_proj = nn.Linear(3, dim, bias=False)
        self.pros_drop = nn.Dropout(dropout)
        self.local_proj = nn.Linear(dim, self.LOCAL_OUT_DIM, bias=False)

    def encode_context(
        self,
        phones: torch.Tensor,
        side_feats: torch.Tensor,
        phone_mask: torch.Tensor,
        phone_lens: torch.Tensor,
        is_stress: torch.Tensor,
        is_sep: torch.Tensor,
    ) -> dict:
        m = phone_mask[:, :, None].to(self.emb.weight.dtype)
        m_cf = phone_mask[:, None, :].to(self.emb.weight.dtype)
        x = (self.emb(phones) + self.side_proj(side_feats.to(self.emb.weight.dtype))) * m

        xcf = x.transpose(1, 2)
        for blk in self.conv_blocks:
            xcf = blk(xcf, m_cf)
        x = xcf.transpose(1, 2)
        for blk in self.attn_blocks:
            x = blk(x, phone_mask)
        h_phone = self.final_norm(x) * m

        dur_h = self.dur_drop(F.silu(self.dur_fc1(h_phone))) * m
        dur_logits = self.dur_proj(dur_h).float()
        probs = torch.softmax(dur_logits, dim=-1)
        exp_dur = (probs * self.dur_values[None, None, :]).sum(dim=-1)
        exp_dur = torch.where(is_stress, torch.ones_like(exp_dur), exp_dur) * phone_mask.float()

        pb = self.phrase_budget_head(h_phone, exp_dur, phone_mask, phone_lens, is_stress, is_sep, side_feats)
        pros_base = self.pros_fc1(h_phone) * m
        return dict(
            h_phone=h_phone,
            pros_base=pros_base,
            dur_logits=dur_logits,
            exp_dur=exp_dur,
            **pb,
        )

    def decode_local_prosody(self, pros_base: torch.Tensor, style_vec: torch.Tensor, phone_mask: torch.Tensor) -> dict:
        B, P, _ = pros_base.shape
        m = phone_mask[:, :, None].to(pros_base.dtype)
        sty = self.style_proj(style_vec.to(pros_base.dtype))[:, None, :]
        loc = self.local_proj(self.pros_drop(F.silu(pros_base + sty)) * m).float()  # [B, P, 17]
        v_knots = loc[:, :, 0:3]
        rms_knots = loc[:, :, 3:5]
        f0_a = loc[:, :, 5:7]
        f0_B = loc[:, :, 7 : 7 + 2 * PITCH_RANK].view(B, P, 2, PITCH_RANK)
        f0_sigma = F.softplus(loc[:, :, 7 + 2 * PITCH_RANK : 9 + 2 * PITCH_RANK]) + 0.05
        return dict(
            v_knots=v_knots,
            rms_knots=rms_knots,
            f0_a=f0_a,
            f0_B=f0_B,
            f0_sigma=f0_sigma,
        )


class AcousticPhoneAdapter(nn.Module):
    """Phone-rate acoustic adapter consuming sg(h_phone) + acoustic phone embedding + side_feats -> 192-dim coarticulated features."""

    def __init__(
        self,
        in_phone_dim: int = 128,
        emb_dim: int = 64,
        out_dim: int = 192,
        expansion: int = 384,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.ac_emb = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=0)
        self.in_proj = nn.Linear(in_phone_dim + emb_dim + SIDE_FEAT_DIM, out_dim, bias=False)
        self.block = SymmetricConvNeXtBlock(out_dim, expansion, kernel_size=5, dilation=1, dropout=dropout)
        self.out_norm = RMSNorm(out_dim)

    def forward(
        self,
        h_phone_detached: torch.Tensor,
        phones: torch.Tensor,
        side_feats: torch.Tensor,
        phone_mask: torch.Tensor,
    ) -> torch.Tensor:
        dtype = self.ac_emb.weight.dtype
        m = phone_mask[:, :, None].to(dtype)
        m_cf = phone_mask[:, None, :].to(dtype)
        x = torch.cat([h_phone_detached.detach().to(dtype), self.ac_emb(phones), side_feats.to(dtype)], dim=-1)
        x = self.in_proj(x) * m
        x = self.block(x.transpose(1, 2), m_cf).transpose(1, 2)
        return self.out_norm(x) * m


class CausalConvNeXtBlock(nn.Module):
    def __init__(self, dim: int = 256, expansion: int = 640, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        self.norm = RMSNorm(dim, channel_first=True)
        self.dwconv = CausalDepthwiseConv1d(dim, kernel_size=kernel_size, dilation=dilation)
        self.pw1 = nn.Conv1d(dim, expansion, 1, bias=False)
        self.pw2 = nn.Conv1d(expansion, dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm(x)
        h, new_state = self.dwconv(h, state)
        h = self.pw2(F.silu(self.pw1(h)))
        return x + self.drop(h), new_state

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.dwconv.init_state(batch_size, device, dtype)


class HarmonicCombEmbeddingV3(nn.Module):
    """Full 100-bin export-foldable Slaney harmonic comb (0..11,025 Hz): returns backbone embedding + zero-mean AC comb."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        comb_std, comb_ac = build_slaney_harmonic_comb_tables("cpu")
        self.register_buffer("comb_std", comb_std, persistent=False)  # [593, 100]
        self.register_buffer("comb_ac", comb_ac, persistent=False)    # [593, 100]
        self.proj = nn.Linear(N_MELS, out_dim, bias=False)
        gen = torch.Generator(device="cpu").manual_seed(0xC04B51A7)
        with torch.no_grad():
            self.proj.weight.normal_(mean=0.0, std=0.02, generator=gen)

    def forward(self, f0_st: torch.Tensor, v_hard: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Args: f0_st, v_hard [B, T] -> Returns (emb [B, out_dim, T], comb_ac_v [B, 100, T])."""
        idx_f = ((f0_st.float() - float(COMB_ST_MIN)) * float(COMB_STEPS_PER_ST)).clamp(0.0, float(COMB_N_ENTRIES - 1))
        lo = idx_f.floor().long()
        hi = (lo + 1).clamp_max(COMB_N_ENTRIES - 1)
        frac = (idx_f - lo.float()).unsqueeze(-1)
        vf = v_hard.float().unsqueeze(-1)

        c_std = ((1.0 - frac) * F.embedding(lo, self.comb_std) + frac * F.embedding(hi, self.comb_std)) * vf
        c_ac = ((1.0 - frac) * F.embedding(lo, self.comb_ac) + frac * F.embedding(hi, self.comb_ac)) * vf

        emb = self.proj(c_std.to(self.proj.weight.dtype)).transpose(1, 2).contiguous()
        comb_ac_v = c_ac.transpose(1, 2).contiguous()  # FP32 [B, 100, T]
        return emb, comb_ac_v


class CausalFreqPostBlock(nn.Module):
    """Strictly causal 2D frequency-time depthwise-separable ConvNeXt block operating on [B, C, 100, T]."""

    def __init__(self, ch: int = 16, expansion: int = 32, k_f: int = 5, k_t: int = 3):
        super().__init__()
        self.ch = ch
        self.k_f = k_f
        self.k_t = k_t
        self.pad_f = k_f // 2
        self.left_t = k_t - 1
        self.norm = RMSNorm2d(ch)
        self.dwconv = nn.Conv2d(ch, ch, kernel_size=(k_f, k_t), groups=ch, bias=False)
        self.pw1 = nn.Conv2d(ch, expansion, kernel_size=(1, 1), bias=False)
        self.pw2 = nn.Conv2d(expansion, ch, kernel_size=(1, 1), bias=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros((batch_size, self.ch, N_MELS, self.left_t), device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm(x)
        if state is None:
            h_pad = F.pad(h, (self.left_t, 0, self.pad_f, self.pad_f))
            h = self.dwconv(h_pad)
            new_state = None
        else:
            h_cat = torch.cat([state, h], dim=-1)
            new_state = h_cat[:, :, :, -self.left_t :].contiguous() if self.left_t > 0 else state
            h_pad = F.pad(h_cat, (0, 0, self.pad_f, self.pad_f))
            h = self.dwconv(h_pad)
        h = self.pw2(F.silu(self.pw1(h)))
        return x + h, new_state


class CausalFreqPost2d(nn.Module):
    """Lightweight strictly causal 2D frequency-time residual refiner (+0.26M MACs/frame, 25.6 KB streaming state)."""

    def __init__(self, ch: int = 16, expansion: int = 32, k_f: int = 5, k_t: int = 3):
        super().__init__()
        self.in_proj = nn.Conv2d(3, ch, kernel_size=(1, 1), bias=False)
        self.blocks = nn.ModuleList([CausalFreqPostBlock(ch, expansion, k_f=k_f, k_t=k_t) for _ in range(2)])
        self.out_norm = RMSNorm2d(ch)
        self.out_proj = nn.Conv2d(ch, 1, kernel_size=(1, 1), bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
        return [blk.init_state(batch_size, device, dtype) for blk in self.blocks]

    def forward(
        self,
        y_base: torch.Tensor,
        comb_ac_v: torch.Tensor,
        v_hard: torch.Tensor,
        states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Inputs: y_base [B, 100, T], comb_ac_v [B, 100, T], v_hard [B, T] -> Returns delta [B, 100, T] FP32."""
        dtype = self.in_proj.weight.dtype
        v_2d = v_hard[:, None, :].expand(-1, N_MELS, -1)
        inp = torch.stack([y_base, comb_ac_v, v_2d], dim=1).to(dtype)  # [B, 3, 100, T]
        x = self.in_proj(inp)
        new_states = [] if states is not None else None
        for i, blk in enumerate(self.blocks):
            st = None if states is None else states[i]
            x, nst = blk(x, st)
            if new_states is not None:
                new_states.append(nst)
        delta = self.out_proj(self.out_norm(x)).squeeze(1).float()
        return delta, new_states


class AcousticGeneratorV3(nn.Module):
    """1-pass strictly causal 8-block ConvNeXt + explicit Source-Filter head + causal 2D FreqPost (~2.99M MACs/frame)."""

    DILATIONS = (1, 2, 4, 8, 1, 2, 4, 8)

    def __init__(self, in_dim: int = 200, dim: int = 256, expansion: int = 640, dropout: float = 0.05):
        super().__init__()
        self.dim = dim
        self.in_proj = nn.Conv1d(in_dim, dim, 1, bias=False)
        self.blocks = nn.ModuleList(
            [CausalConvNeXtBlock(dim, expansion, kernel_size=5, dilation=d, dropout=dropout) for d in self.DILATIONS]
        )
        self.out_norm = RMSNorm(dim, channel_first=True)
        # Explicit Source-Filter head: y_base = e(t, f) + v * softplus(g(t, f)) * c_ac(F0_t, f)
        self.env_proj = nn.Conv1d(dim, N_MELS, 1, bias=False)
        self.gain_proj = nn.Conv1d(dim, N_MELS, 1, bias=True)
        nn.init.zeros_(self.gain_proj.weight)
        nn.init.constant_(self.gain_proj.bias, -2.0)  # softplus(-2.0) ~= 0.127 gentle harmonic start
        self.freq_post = CausalFreqPost2d(ch=16, expansion=32, k_f=5, k_t=3)
        with torch.random.fork_rng(devices=[]):
            self.comb_emb = HarmonicCombEmbeddingV3(out_dim=dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict:
        return dict(
            backbone=[blk.init_state(batch_size, device, dtype) for blk in self.blocks],
            freq_post=self.freq_post.init_state(batch_size, device, dtype),
        )

    def forward(
        self,
        frame_in: torch.Tensor,
        f0_st: torch.Tensor,
        v_hard: torch.Tensor,
        states: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict | None]:
        """Returns (y_hat [B, 100, T] FP32, y_base [B, 100, T] FP32, new_states)."""
        comb_h, comb_ac_v = self.comb_emb(f0_st, v_hard)
        x = self.in_proj(frame_in) + comb_h.to(frame_in.dtype)

        bb_states = None if states is None else states["backbone"]
        new_bb = [] if states is not None else None
        for i, blk in enumerate(self.blocks):
            st = None if bb_states is None else bb_states[i]
            x, nst = blk(x, st)
            if new_bb is not None:
                new_bb.append(nst)

        h = self.out_norm(x)
        env = self.env_proj(h).float()
        gain = F.softplus(self.gain_proj(h).float())
        y_base = env + gain * comb_ac_v

        fp_states = None if states is None else states["freq_post"]
        delta_2d, new_fp = self.freq_post(y_base, comb_ac_v, v_hard, states=fp_states)
        y_hat = y_base + delta_2d
        new_states = None if states is None else dict(backbone=new_bb, freq_post=new_fp)
        return y_hat, y_base, new_states


class Stage2V3Model(nn.Module):
    """Complete Stage 2 v3 deterministic acoustic TTS model with persistent train-only prosody buffers."""

    def __init__(self, planner_dropout: float = 0.10, acoustic_dropout: float = 0.05):
        super().__init__()
        self.planner = PhonePlannerV3(dim=128, expansion=384, dropout=planner_dropout)
        self.adapter = AcousticPhoneAdapter(in_phone_dim=128, emb_dim=64, out_dim=192, expansion=384, dropout=acoustic_dropout)
        self.acoustic = AcousticGeneratorV3(in_dim=200, dim=256, expansion=640, dropout=acoustic_dropout)

        self.register_buffer("phrase_mean", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("phrase_std", torch.ones(3, dtype=torch.float32))
        self.register_buffer("local_f0_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("local_f0_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("local_rms_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("local_rms_std", torch.tensor(1.0, dtype=torch.float32))

    def set_prosody_stats(self, stats: dict):
        dev = self.phrase_mean.device
        self.phrase_mean.copy_(torch.tensor(stats["phrase_mean"], device=dev, dtype=torch.float32))
        self.phrase_std.copy_(torch.tensor(stats["phrase_std"], device=dev, dtype=torch.float32))
        self.local_f0_mean.fill_(float(stats["local_f0_mean"]))
        self.local_f0_std.fill_(float(stats["local_f0_std"]))
        self.local_rms_mean.fill_(float(stats["local_rms_mean"]))
        self.local_rms_std.fill_(float(stats["local_rms_std"]))

    def unstandardize_phrase_register_span(self, style_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        med_f0 = style_std[:, 0].float() * self.phrase_std[0] + self.phrase_mean[0]
        log_span = (style_std[:, 1].float() * self.phrase_std[1] + self.phrase_mean[1]).clamp(-1.0, 3.5)
        span_f0 = torch.exp(log_span).clamp_min(MIN_F0_SPAN_ST)
        return med_f0, span_f0

    @torch.inference_mode()
    def synthesize_utterance(
        self,
        phones: np.ndarray,
        side_feats: np.ndarray,
        is_stress: np.ndarray,
        plan_seed: int = 42,
        phrase_temp: float = 0.35,
        plan_temp: float = 0.35,
        oracle_durations: np.ndarray | None = None,
        oracle_style_std: np.ndarray | None = None,
        oracle_voiced_frame: np.ndarray | None = None,
        oracle_f0_st_frame: np.ndarray | None = None,
        oracle_f0_knots_norm: np.ndarray | None = None,
        oracle_f0_valid_mask: np.ndarray | None = None,
        oracle_rms_knots_std: np.ndarray | None = None,
        chunk_sizes: list[int] | None = None,
        device: torch.device | str | None = None,
    ) -> dict:
        """Synthesize one utterance (full or chunked streaming) with exact <=1e-5 streaming parity and zero acoustic noise."""
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        phones_np = np.asarray(phones, dtype=np.int64)
        stress_np = np.asarray(is_stress, dtype=np.bool_)
        sep_np = is_separator_phone(phones_np)
        P = len(phones_np)

        p_t = torch.from_numpy(phones_np)[None].to(dev)
        p_mask = torch.ones((1, P), dtype=torch.bool, device=dev)
        p_len = torch.tensor([P], dtype=torch.long, device=dev)
        s_t = torch.from_numpy(np.asarray(side_feats, dtype=np.float32))[None].to(dev)
        st_t = torch.from_numpy(stress_np)[None].to(dev)
        sp_t = torch.from_numpy(sep_np)[None].to(dev)

        ctx = self.planner.encode_context(p_t, s_t, p_mask, p_len, st_t, sp_t)
        h_ac = self.adapter(ctx["h_phone"], p_t, s_t, p_mask)  # [1, P, 192]

        # Deterministic additive + bounded-rate duration allocation (strictly invariant to plan_seed!)
        if oracle_durations is not None:
            durations = np.asarray(oracle_durations, dtype=np.int64)
        else:
            durations = allocate_group_bounded_durations(
                ctx["exp_dur"][0].cpu().numpy(),
                stress_np,
                sep_np,
                e_lex_raw=float(ctx["e_lex_pred"][0].item()),
                e_sep_raw=float(ctx["e_sep_pred"][0].item()),
            )
        T = int(durations.sum())

        p_sd = int(plan_seed)
        if oracle_style_std is not None:
            style_vec = torch.from_numpy(np.asarray(oracle_style_std, dtype=np.float32))[None].to(dev)
        else:
            gen_sty = torch.Generator(device=dev).manual_seed((p_sd ^ 0x51A7E301) & 0x7FFFFFFF)
            style_vec = self.planner.phrase_budget_head.sample_style(
                ctx["style_mean"], ctx["style_L"], temperature=phrase_temp, generator=gen_sty
            )

        loc = self.planner.decode_local_prosody(ctx["pros_base"], style_vec, p_mask)

        p_idx_np, timing_np = build_frame_expansion_indices(durations)
        p_idx = torch.from_numpy(p_idx_np)[None].to(dev)
        timing = torch.from_numpy(timing_np)[None].to(dev)
        fmask = torch.ones((1, T), dtype=torch.bool, device=dev)

        # Boundary-continuous frame-lattice voicing (+ 1-frame V-U-V gap closing on predicted voicing)
        if oracle_voiced_frame is not None:
            v_hard_np = np.asarray(oracle_voiced_frame, dtype=np.float32)
            v_hard = torch.from_numpy(v_hard_np)[None].to(dev)
        else:
            v_logits_f = interpolate_voicing_logits_to_frames(loc["v_knots"], p_idx, timing[:, :, 0], phone_mask=p_mask)
            v_hard_np = close_1frame_voicing_gaps_np((v_logits_f[0] > 0.0).float().cpu().numpy())
            v_hard = torch.from_numpy(v_hard_np)[None].to(dev)

        # Frame F0: exact frame YIN F0 (OF diagnostic) OR smooth cross-phone interpolated knots (OP/E2E)
        if oracle_f0_st_frame is not None:
            f0_st_np = np.asarray(oracle_f0_st_frame, dtype=np.float32)
            f0_st_frame = torch.from_numpy(f0_st_np)[None].to(dev) * v_hard
            f0_std_frame = (
                (f0_st_frame - float(self.local_f0_mean.item())) / max(float(self.local_f0_std.item()), 1e-4)
            ) * v_hard
        else:
            med_f0_st, span_f0_st = self.unstandardize_phrase_register_span(style_vec)
            if oracle_f0_knots_norm is not None:
                q_knots_np = np.asarray(oracle_f0_knots_norm, dtype=np.float32)
                v2_mask_np = (
                    np.asarray(oracle_f0_valid_mask, dtype=np.bool_)
                    if oracle_f0_valid_mask is not None
                    else derive_half_phone_voicing_mask_np(v_hard_np, durations)
                )
            else:
                if plan_temp > 0.0:
                    gen_z = torch.Generator(device=dev).manual_seed((p_sd ^ 0x51A7E309) & 0x7FFFFFFF)
                    z_lat = torch.randn((1, PITCH_RANK), device=dev, dtype=torch.float32, generator=gen_z) * float(plan_temp)
                    q_knots_t = loc["f0_a"] + torch.einsum("bpik,bk->bpi", loc["f0_B"], z_lat)
                else:
                    q_knots_t = loc["f0_a"]
                q_knots_np = q_knots_t[0].cpu().numpy()
                v2_mask_np = derive_half_phone_voicing_mask_np(v_hard_np, durations)

            q_frame_np = interpolate_f0_knots_continuous_np(q_knots_np, durations, valid_2=v2_mask_np)
            q_frame = torch.from_numpy(q_frame_np)[None].to(dev)
            f0_std_frame, f0_st_frame = rescale_pitch_contour_to_frames(
                q_frame,
                v_hard,
                fmask,
                med_f0_st,
                span_f0_st,
                f0_global_mean=float(self.local_f0_mean.item()),
                f0_global_std=float(self.local_f0_std.item()),
                max_expansion=2.0,
            )

        # Smooth cross-phone continuous RMS interpolation (eliminates phone-edge energy steps)
        rms_knots_np = (
            np.asarray(oracle_rms_knots_std, dtype=np.float32)
            if oracle_rms_knots_std is not None
            else loc["rms_knots"][0].cpu().numpy()
        )
        rms_frame_np = interpolate_f0_knots_continuous_np(rms_knots_np, durations, valid_2=None)
        rms_frame = torch.from_numpy(rms_frame_np)[None].to(dev)

        h_exp = torch.gather(h_ac, 1, p_idx.unsqueeze(-1).expand(1, T, self.adapter.out_dim))
        pros_frame = torch.stack([v_hard, f0_std_frame, rms_frame], dim=-1)  # [1, T, 3]
        frame_in_cf = torch.cat([h_exp, pros_frame.to(h_exp.dtype), timing.to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()

        if chunk_sizes is None:
            y_std, y_base, _ = self.acoustic(frame_in_cf, f0_st_frame, v_hard, states=None)
        else:
            ac_state = self.acoustic.init_state(1, dev, frame_in_cf.dtype)
            chunks_y, chunks_b = [], []
            cursor = 0
            c_idx = 0
            while cursor < T:
                cs = chunk_sizes[c_idx] if c_idx < len(chunk_sizes) else chunk_sizes[-1]
                c_idx += 1
                end = min(T, cursor + cs)
                yc, bc, ac_state = self.acoustic(
                    frame_in_cf[:, :, cursor:end], f0_st_frame[:, cursor:end], v_hard[:, cursor:end], states=ac_state
                )
                chunks_y.append(yc)
                chunks_b.append(bc)
                cursor = end
            y_std = torch.cat(chunks_y, dim=-1)
            y_base = torch.cat(chunks_b, dim=-1)

        mel_raw_v4 = unstandardize_for_v4(y_std)
        return dict(
            durations=durations,
            exp_dur=ctx["exp_dur"][0].cpu().numpy(),
            v_hard_frame=v_hard[0].cpu().numpy(),
            f0_st_frame=f0_st_frame[0].cpu().numpy(),
            f0_std_frame=f0_std_frame[0].cpu().numpy(),
            y_std=y_std,
            y_base=y_base,
            mel_raw_v4=mel_raw_v4,
        )


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for ep, mp in zip(self.ema.parameters(), model.parameters(), strict=True):
            if mp.requires_grad:
                ep.data.mul_(d).add_(mp.data, alpha=1.0 - d)
            else:
                ep.data.copy_(mp.data)
        for eb, mb in zip(self.ema.buffers(), model.buffers(), strict=True):
            eb.copy_(mb)
