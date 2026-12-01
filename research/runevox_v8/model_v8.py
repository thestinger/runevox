"""RuneVox v8 Native 44.1 kHz Multi-Speaker Base (`RuneVoxV8Base`) + Plug-In `.rvvoice` Controls.

Design invariants:
- Frozen base (`base.runevox`, ~5.5 MB W8A8+FP16) with plug-in `.rvvoice` voice packs:
  - Tier 1a: compact `(s_plan [16], s_ac [48])` code + 8 calibration scalars (< 1 KB)
  - Tier 1b: direct pre-projected FP16 `VoiceControls` (~27 KB) — 0 extra hot-path MACs,
    directly fine-tunable for unseen voices without retraining the base!
  - Tier 2 (optional): FP16 exported tensor overrides (`adapter.emb_proj`, 8 trunk dwconvs,
    `head.freq_pos`, ~105 KB) — 0 new kernels, 0 INT8 interaction.
- Zero-MAC output-side FiLM folding: every trunk `pw1`/`pw2` `(gamma, beta)` applies on the
  linear output BEFORE SiLU / residual add so the ARM64 W8A8 GEMM epilogue folds
  `row_scale' = row_scale * (1 + gamma)`, `bias' = bias * (1 + gamma) + beta` at voice load time.
- Shared physical prosody coordinates: planner predicts speaker-relative `(mu, rmed)` and converts
  to physical semitones/log-RMS; trunk & HarmOsc consume GLOBAL shared physical coordinates so
  deep bass (90 Hz) and soprano (220 Hz) never collapse to `z = 0`.
- Native 44.1 kHz `H1024Full513Slim` head (4.65M MACs/frame, exact `1024/256` causal OLA).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from research.runevox_v7.features import (
    NUM_PHONE_CLASSES,
    SIDE_FEAT_DIM_V7,
    apply_voicing_morphology_np,
    build_acoustic_knot_spans,
    render_shared_knots_np,
)
from research.runevox_v7.planner import (
    PhraseBaselineHeadV7,
    ProsodyFlowHead,
    unpack_knot_pairs_to_flat,
)
from research.stage2_v3.features import (
    F0_REF_HZ,
    MAX_DURATION,
    VOCAB_SIZE,
    allocate_group_bounded_durations,
    build_frame_expansion_indices,
    interpolate_voicing_logits_to_frames,
    is_separator_phone,
)
from research.stage2_v3.model import CausalDepthwiseConv1d, RMSNorm, RoPEAttentionBlock, SymmetricConvNeXtBlock
from research.stage2_v5.model import SharedMLPConvNeXtPass

from .heads44k import H1024Full513SlimHead, Head44kState
from .source44k import (
    HOP_LENGTH_44K,
    N_BINS_44K,
    SAMPLE_RATE_44K,
    CausalHannSTFT1024Hop256,
    SourceState44k,
    synthesize_harmonic22k_and_noise44k,
)
from research.runevox_v6.source import CausalHannSTFT512Hop128

S_PLAN_DIM = 16
S_AC_DIM = 48
TRUNK_DIM = 256
TRUNK_EXP = 448
TRUNK_BLOCKS = 8
HEAD_EQ_KNOTS = 32
FILM_LOG_BOUND = 0.35  # 1 + gamma in [0.705, 1.419], W8A8-safe!
HEAD_EQ_BOUND = 0.45   # +/- ~3.9 dB log-amplitude spectral tilt/EQ per voice

# Global physical prosody coordinates (shared across all speakers!)
GLOBAL_F0_MEAN_ST = 18.0  # ~155.6 Hz
GLOBAL_F0_STD_ST = 6.0    # +/- 1 std covers 110..220 Hz
GLOBAL_RMS_MEAN = -3.2
GLOBAL_RMS_STD = 1.4
F0_MIN_HZ_V8 = 50.0       # Deep bass safe (expanded from 65 Hz)
F0_MAX_HZ_V8 = 550.0


@dataclass
class VoiceControls:
    """Prepared per-voice modulation bundle (mirrors `.rvvoice` Tier 1b payload, 0 extra hot-path MACs)."""
    # Planner biases (from s_plan)
    dur_bias: torch.Tensor          # [B, 192]
    phrase_bias: torch.Tensor       # [B, 96]
    v_bias: torch.Tensor            # [B, 192]
    flow_g_bias: torch.Tensor       # [B, 128]
    # Adapter controls (from s_ac)
    ad_in_bias: torch.Tensor        # [B, 192]
    ad_out_scale: torch.Tensor      # [B, 192] = 1 + gamma
    ad_out_bias: torch.Tensor       # [B, 192]
    # Trunk controls (from s_ac) — all fold into W8A8 GEMM epilogues!
    tr_in_bias: torch.Tensor        # [B, 256]
    tr_pw1_scale: torch.Tensor      # [B, 8, 448] = 1 + gamma
    tr_pw1_bias: torch.Tensor       # [B, 8, 448]
    tr_pw2_scale: torch.Tensor      # [B, 8, 256] = 1 + gamma
    tr_pw2_bias: torch.Tensor       # [B, 8, 256]
    # Head controls (from s_ac) — fold into head.gain_proj_b & up_dw epilogue!
    hd_sub_bias: torch.Tensor       # [B, 256]
    hd_eq_h_513: torch.Tensor       # [B, 513] additive log-gain bias
    hd_eq_n_513: torch.Tensor       # [B, 513] additive log-gain bias

    def num_tier1b_scalars(self) -> int:
        # Compact knots (32+32) instead of interpolated 513+513 for on-disk count
        return (
            192 + 96 + 192 + 128
            + 192 * 3
            + 256 + TRUNK_BLOCKS * (2 * TRUNK_EXP + 2 * TRUNK_DIM)
            + 256 + 2 * HEAD_EQ_KNOTS
        )


class SpeakerConditionerV8(nn.Module):
    """Maps compact `(s_plan [16], s_ac [48])` into bounded zero-MAC `VoiceControls`."""

    def __init__(self, s_plan_dim: int = S_PLAN_DIM, s_ac_dim: int = S_AC_DIM):
        super().__init__()
        self.s_plan_dim = s_plan_dim
        self.s_ac_dim = s_ac_dim
        # Planner biases (zero-init so s_plan=0 is exact neutral population base!)
        self.plan_proj = nn.Linear(s_plan_dim, 192 + 96 + 192 + 128, bias=False)
        # Adapter controls
        self.ad_proj = nn.Linear(s_ac_dim, 192 * 3, bias=False)
        # Trunk controls: in_bias + 8 * (pw1_scale + pw1_bias + pw2_scale + pw2_bias)
        self.tr_per_blk = 2 * TRUNK_EXP + 2 * TRUNK_DIM
        self.tr_proj = nn.Linear(s_ac_dim, TRUNK_DIM + TRUNK_BLOCKS * self.tr_per_blk, bias=False)
        # Head controls: sub_bias + 32 H knots + 32 N knots
        self.hd_proj = nn.Linear(s_ac_dim, TRUNK_DIM + 2 * HEAD_EQ_KNOTS, bias=False)

        for m in (self.plan_proj, self.ad_proj, self.tr_proj, self.hd_proj):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, s_plan: torch.Tensor, s_ac: torch.Tensor) -> VoiceControls:
        B = s_plan.shape[0]
        p = self.plan_proj(s_plan.float())
        dur_b, phr_b, v_b, fl_b = torch.split(p, [192, 96, 192, 128], dim=-1)

        ad = self.ad_proj(s_ac.float())
        ad_in_b, ad_g_raw, ad_out_b = torch.split(ad, [192, 192, 192], dim=-1)
        ad_out_scale = torch.exp(FILM_LOG_BOUND * torch.tanh(ad_g_raw))

        tr = self.tr_proj(s_ac.float())
        tr_in_b = tr[:, :TRUNK_DIM]
        tr_rest = tr[:, TRUNK_DIM:].view(B, TRUNK_BLOCKS, self.tr_per_blk)
        pw1_g_raw, pw1_b, pw2_g_raw, pw2_b = torch.split(
            tr_rest, [TRUNK_EXP, TRUNK_EXP, TRUNK_DIM, TRUNK_DIM], dim=-1
        )
        tr_pw1_scale = torch.exp(FILM_LOG_BOUND * torch.tanh(pw1_g_raw))
        tr_pw2_scale = torch.exp(FILM_LOG_BOUND * torch.tanh(pw2_g_raw))

        hd = self.hd_proj(s_ac.float())
        hd_sub_b, eq_h_k, eq_n_k = torch.split(hd, [TRUNK_DIM, HEAD_EQ_KNOTS, HEAD_EQ_KNOTS], dim=-1)
        eq_h_k = HEAD_EQ_BOUND * torch.tanh(eq_h_k)
        eq_n_k = HEAD_EQ_BOUND * torch.tanh(eq_n_k)
        # Linearly interpolate 32 knots -> 513 bins once at voice-prepare time
        hd_eq_h = F.interpolate(eq_h_k[:, None, :], size=N_BINS_44K, mode="linear", align_corners=True)[:, 0, :]
        hd_eq_n = F.interpolate(eq_n_k[:, None, :], size=N_BINS_44K, mode="linear", align_corners=True)[:, 0, :]

        return VoiceControls(
            dur_bias=dur_b,
            phrase_bias=phr_b,
            v_bias=v_b,
            flow_g_bias=fl_b,
            ad_in_bias=ad_in_b,
            ad_out_scale=ad_out_scale,
            ad_out_bias=ad_out_b,
            tr_in_bias=tr_in_b,
            tr_pw1_scale=tr_pw1_scale,
            tr_pw1_bias=pw1_b,
            tr_pw2_scale=tr_pw2_scale,
            tr_pw2_bias=pw2_b,
            hd_sub_bias=hd_sub_b,
            hd_eq_h_513=hd_eq_h,
            hd_eq_n_513=hd_eq_n,
        )


class PhonePlannerV8(nn.Module):
    """Speaker-conditioned PhonePlannerV8 (`h_phone` encoder stays speaker-free; `s_plan` modulates heads + ProsodyFlow)."""

    def __init__(
        self,
        dim: int = 192,
        expansion: int = 512,
        side_dim: int = SIDE_FEAT_DIM_V7,
        flow_dim: int = 128,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.dim = dim
        self.expansion = expansion
        self.side_dim = side_dim
        self.flow_dim = flow_dim

        # Pure linguistic phone encoder (100% speaker-free!)
        self.emb = nn.Embedding(VOCAB_SIZE, dim, padding_idx=0)
        self.pclass_emb = nn.Embedding(NUM_PHONE_CLASSES, dim, padding_idx=0)
        self.side_proj = nn.Linear(side_dim, dim, bias=False)
        self.conv0 = SymmetricConvNeXtBlock(dim, expansion, kernel_size=5, dilation=1, dropout=dropout)
        self.conv1 = SymmetricConvNeXtBlock(dim, expansion, kernel_size=5, dilation=2, dropout=dropout)
        self.conv2 = SymmetricConvNeXtBlock(dim, expansion, kernel_size=5, dilation=4, dropout=dropout)
        self.attn0 = RoPEAttentionBlock(dim, heads=6, expansion=expansion, dropout=dropout)
        self.attn1 = RoPEAttentionBlock(dim, heads=6, expansion=expansion, dropout=dropout)
        self.final_norm = RMSNorm(dim)

        # Speaker-modulated duration head
        self.dur_fc1 = nn.Linear(dim, dim, bias=False)
        self.dur_drop = nn.Dropout(dropout)
        self.dur_proj = nn.Linear(dim, MAX_DURATION, bias=False)
        self.register_buffer("dur_bins", torch.arange(1, MAX_DURATION + 1, dtype=torch.float32), persistent=False)

        # Speaker-modulated phrase baseline head
        self.phrase_head = PhraseBaselineHeadV7(dim=dim, dropout=dropout)

        # Speaker-modulated shared-boundary 3-knot voicing head on acoustic phones (~is_stress)
        self.v_fc1 = nn.Linear(dim + 2, dim, bias=False)
        self.v_drop = nn.Dropout(dropout)
        self.v_proj = nn.Linear(dim, 3, bias=True)
        self.eos_emb = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.eos_emb, std=0.02)

        # Speaker-modulated ProsodyFlow (OT-CFM)
        self.prosody_head = ProsodyFlowHead(enc_dim=dim, flow_dim=flow_dim)

    def encode_linguistic(
        self,
        phones: torch.Tensor,
        pclass: torch.Tensor,
        side_feats: torch.Tensor,
        phone_mask: torch.Tensor,
    ) -> torch.Tensor:
        dtype = self.emb.weight.dtype
        m = phone_mask[:, :, None].to(dtype)
        m_cf = phone_mask[:, None, :].to(dtype)
        x = (self.emb(phones) + self.pclass_emb(pclass) + self.side_proj(side_feats[:, :, : self.side_dim].to(dtype))) * m
        xcf = self.conv2(self.conv1(self.conv0(x.transpose(1, 2), m_cf), m_cf), m_cf)
        x = self.attn1(self.attn0(xcf.transpose(1, 2), phone_mask), phone_mask)
        return self.final_norm(x) * m

    def forward_duration_and_baseline(
        self,
        h_phone: torch.Tensor,
        phone_mask: torch.Tensor,
        phone_lens: torch.Tensor,
        is_stress: torch.Tensor,
        is_sep: torch.Tensor,
        side_feats: torch.Tensor,
        vc: VoiceControls,
    ) -> dict:
        m = phone_mask[:, :, None].to(h_phone.dtype)
        dur_h = F.silu(self.dur_fc1(h_phone) + vc.dur_bias[:, None, :].to(h_phone.dtype))
        dur_logits = self.dur_proj(self.dur_drop(dur_h)) * m
        dur_probs = F.softmax(dur_logits.float(), dim=-1)
        exp_dur = (dur_probs * self.dur_bins[None, None, :]).sum(dim=-1)

        # Phrase baseline head with speaker bias before SiLU
        B = h_phone.shape[0]
        mf = phone_mask[:, :, None].float()
        denom = mf.sum(dim=1).clamp_min(1.0)
        mean_h = (h_phone.float() * mf).sum(dim=1) / denom
        last_idx = (phone_lens - 1).clamp_min(0)
        last_h = h_phone.float()[torch.arange(B, device=h_phone.device), last_idx]
        log_p = (torch.log(phone_lens.float().clamp_min(1.0)) / math.log(256.0))[:, None]
        stress_f = (is_stress.float() * phone_mask.float()).sum(dim=1, keepdim=True) / denom
        space_f = (side_feats[:, :, 4].float() * phone_mask.float()).sum(dim=1, keepdim=True) / denom
        punct_f = (side_feats[:, :, 5].float() * phone_mask.float()).sum(dim=1, keepdim=True) / denom
        inp = torch.cat([mean_h, last_h, log_p, stress_f, space_f, punct_f], dim=-1).to(h_phone.dtype)
        ph_h = F.silu(self.phrase_head.fc1(inp) + vc.phrase_bias.to(h_phone.dtype))
        out = self.phrase_head.fc2(self.phrase_head.drop(ph_h)).float()

        sep_m = (phone_mask & (~is_stress) & is_sep).float()
        lex_m = (phone_mask & (~is_stress) & (~is_sep)).float()
        cap = float(MAX_DURATION - 1)
        excess = (exp_dur.float() - 1.0).clamp_min(0.0)
        e_lex_base = (excess * lex_m).sum(dim=1)
        e_sep_base = (excess * sep_m).sum(dim=1)
        rate_lex = torch.exp(self.phrase_head.RATE_LOG_BOUND * torch.tanh(out[:, 0]))
        rate_sep = torch.exp(self.phrase_head.RATE_LOG_BOUND * torch.tanh(out[:, 1]))
        e_lex_pred = torch.minimum(rate_lex * e_lex_base, cap * lex_m.sum(dim=1))
        e_sep_pred = torch.minimum(rate_sep * e_sep_base, cap * sep_m.sum(dim=1))

        base_mean = out[:, 2:4]
        L = torch.zeros((B, 2, 2), device=h_phone.device, dtype=torch.float32)
        L[:, 0, 0] = F.softplus(out[:, 4]) + 0.05
        L[:, 1, 0] = out[:, 5]
        L[:, 1, 1] = F.softplus(out[:, 6]) + 0.05
        return dict(
            dur_logits=dur_logits,
            exp_dur=exp_dur,
            e_lex_pred=e_lex_pred,
            e_sep_pred=e_sep_pred,
            rate_lex=rate_lex,
            rate_sep=rate_sep,
            base_mean=base_mean,
            base_L=L,
        )

    def gather_acoustic_context(
        self,
        h_phone: torch.Tensor,
        ac_idx: torch.Tensor,
        ac_mask: torch.Tensor,
        ac_lens: torch.Tensor,
    ) -> torch.Tensor:
        B, N = ac_idx.shape
        D = h_phone.shape[-1]
        h_ac = torch.gather(h_phone, 1, ac_idx.unsqueeze(-1).expand(B, N, D)) * ac_mask[:, :, None].to(h_phone.dtype)
        eos = self.eos_emb[None, None, :].to(h_phone.dtype).expand(B, 1, D)
        h_seq = torch.cat([h_ac, torch.zeros_like(eos)], dim=1)
        b_idx = torch.arange(B, device=h_phone.device)
        h_seq[b_idx, ac_lens] = eos[:, 0, :]
        return h_seq

    def forward_voicing(
        self,
        h_ac_seq: torch.Tensor,
        ac_log_dur: torch.Tensor,
        ac_mask: torch.Tensor,
        vc: VoiceControls,
    ) -> torch.Tensor:
        N = h_ac_seq.shape[1] - 1
        d_cur = ac_log_dur[:, :N]
        d_prev = torch.cat([torch.zeros_like(d_cur[:, :1]), d_cur[:, :-1]], dim=1)
        d_pair = torch.stack([d_prev, d_cur], dim=-1)
        vin = torch.cat([h_ac_seq[:, :N, :], d_pair.to(h_ac_seq.dtype)], dim=-1)
        vh = F.silu(self.v_fc1(vin) + vc.v_bias[:, None, :].to(h_ac_seq.dtype))
        return self.v_proj(self.v_drop(vh)).float() * ac_mask[:, :, None].float()

    def flow_velocity(
        self,
        y_t: torch.Tensor,
        t_val: torch.Tensor,
        h_ac_seq: torch.Tensor,
        ac_log_dur: torch.Tensor,
        base_std: torch.Tensor,
        kn_mask: torch.Tensor,
        vc: VoiceControls,
    ) -> torch.Tensor:
        fl = self.prosody_head
        B, L, _ = h_ac_seq.shape
        dtype = fl.y_in.weight.dtype
        m = kn_mask[:, :, None].to(dtype)
        m_cf = kn_mask[:, None, :].to(dtype)
        b_exp = base_std[:, None, :].expand(B, L, 2).to(dtype)
        cond_in = torch.cat([h_ac_seq.to(dtype), ac_log_dur[:, :, None].to(dtype), b_exp], dim=-1)
        x = (fl.cond_proj(cond_in) + fl.y_in(y_t.to(dtype))) * m
        # Exact v7 time embedding + speaker prosody modulation before AdaLN layers!
        g_cond = fl._time_embed(t_val, base_std) + vc.flow_g_bias.to(dtype)
        xcf = x.transpose(1, 2)
        for blk in fl.conv_blocks:
            xcf = blk(xcf, m_cf, g_cond)
        x = fl.attn_block(xcf.transpose(1, 2), kn_mask, g_cond)
        return fl.out_proj(fl.out_norm(x)).float() * kn_mask[:, :, None].float()

    @torch.inference_mode()
    def sample_flow(
        self,
        h_ac_seq: torch.Tensor,
        ac_log_dur: torch.Tensor,
        base_std: torch.Tensor,
        kn_mask: torch.Tensor,
        vc: VoiceControls,
        steps: int = 4,
        temperature: float = 0.85,
        y0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, _ = h_ac_seq.shape
        dev = h_ac_seq.device
        y = torch.randn((B, L, 4), device=dev, dtype=torch.float32) * float(temperature) if y0 is None else y0.float() * float(temperature)
        y = y * kn_mask[:, :, None].float()
        dt = 1.0 / float(steps)
        for s in range(steps):
            t_cur = torch.full((B,), s * dt, device=dev, dtype=torch.float32)
            v = self.flow_velocity(y, t_cur, h_ac_seq, ac_log_dur, base_std, kn_mask, vc)
            y = (y + dt * v) * kn_mask[:, :, None].float()
        return y


class AcousticPhoneAdapterV8(nn.Module):
    """3-loop ConvNeXt phone-rate acoustic adapter with speaker bias + output FiLM."""

    def __init__(
        self,
        in_phone_dim: int = 192,
        emb_dim: int = 64,
        side_dim: int = SIDE_FEAT_DIM_V7,
        out_dim: int = 192,
        expansion: int = 384,
        k_loops: int = 3,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.side_dim = side_dim
        self.ac_emb = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=0)
        self.in_proj = nn.Linear(in_phone_dim + emb_dim + side_dim, out_dim, bias=False)
        self.pw1 = nn.Conv1d(out_dim, expansion, 1, bias=False)
        self.pw2 = nn.Conv1d(expansion, out_dim, 1, bias=False)
        dils = (1, 2, 4)[:k_loops]
        self.passes = nn.ModuleList(
            [SharedMLPConvNeXtPass(out_dim, kernel_size=5, dilation=d, dropout=dropout) for d in dils]
        )
        self.out_norm = RMSNorm(out_dim)

    def forward(
        self,
        h_phone_detached: torch.Tensor,
        phones: torch.Tensor,
        side_feats: torch.Tensor,
        phone_mask: torch.Tensor,
        vc: VoiceControls,
    ) -> torch.Tensor:
        dtype = self.ac_emb.weight.dtype
        m = phone_mask[:, :, None].to(dtype)
        m_cf = phone_mask[:, None, :].to(dtype)
        x = (
            self.in_proj(torch.cat([h_phone_detached.detach().to(dtype), self.ac_emb(phones), side_feats[:, :, : self.side_dim].to(dtype)], dim=-1))
            + vc.ad_in_bias[:, None, :].to(dtype)
        ) * m
        xcf = x.transpose(1, 2)
        for pblk in self.passes:
            xcf = pblk(xcf, m_cf, self.pw1, self.pw2)
        out = self.out_norm(xcf.transpose(1, 2))
        out = out * vc.ad_out_scale[:, None, :].to(dtype) + vc.ad_out_bias[:, None, :].to(dtype)
        return out * m


class CausalTrunkBlockV8(nn.Module):
    """Strictly causal k=5 ConvNeXt block with zero-MAC output-side FiLM on `pw1` and `pw2`."""

    def __init__(self, dim: int = TRUNK_DIM, exp: int = TRUNK_EXP, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        self.norm = RMSNorm(dim, channel_first=True)
        self.dwconv = CausalDepthwiseConv1d(dim, kernel_size=kernel_size, dilation=dilation)
        self.pw1 = nn.Conv1d(dim, exp, 1, bias=False)
        self.pw2 = nn.Conv1d(exp, dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        pw1_scale: torch.Tensor,  # [B, exp]
        pw1_bias: torch.Tensor,   # [B, exp]
        pw2_scale: torch.Tensor,  # [B, dim]
        pw2_bias: torch.Tensor,   # [B, dim]
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm(x)
        h, next_state = self.dwconv(h, state=state)
        dtype = h.dtype
        # Output-side FiLM on pw1 -> folds directly into W8A8 GEMM (row_scale', bias') before SiLU!
        h = self.pw1(h) * pw1_scale[:, :, None].to(dtype) + pw1_bias[:, :, None].to(dtype)
        h = self.drop(F.silu(h))
        # Output-side FiLM on pw2 -> folds directly into W8A8 GEMM (row_scale', bias') before residual add!
        h = self.pw2(h) * pw2_scale[:, :, None].to(dtype) + pw2_bias[:, :, None].to(dtype)
        return x + h, next_state


class UnifiedCausalTrunkV8(nn.Module):
    """8x strictly causal ConvNeXt (`dim=256, exp=448, k=5, dilations (1,2,4,8)x2`) with zero-MAC FiLM."""

    DILATIONS = (1, 2, 4, 8, 1, 2, 4, 8)

    def __init__(self, in_dim: int = 200, dim: int = TRUNK_DIM, exp: int = TRUNK_EXP, dropout: float = 0.05):
        super().__init__()
        self.in_dim = in_dim
        self.dim = dim
        self.exp = exp
        self.in_proj = nn.Conv1d(in_dim, dim, 1, bias=False)
        self.blocks = nn.ModuleList(
            [CausalTrunkBlockV8(dim=dim, exp=exp, kernel_size=5, dilation=d, dropout=dropout) for d in self.DILATIONS]
        )

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
        return [blk.dwconv.init_state(batch_size, device, dtype) for blk in self.blocks]

    def forward(
        self,
        frame_in_cf: torch.Tensor,
        vc: VoiceControls,
        states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        dtype = self.blocks[0].norm.weight.dtype
        x = self.in_proj(frame_in_cf.to(dtype)) + vc.tr_in_bias[:, :, None].to(dtype)
        next_states = [] if states is not None else None
        for i, blk in enumerate(self.blocks):
            st = None if states is None else states[i]
            x, nst = blk(
                x,
                vc.tr_pw1_scale[:, i, :],
                vc.tr_pw1_bias[:, i, :],
                vc.tr_pw2_scale[:, i, :],
                vc.tr_pw2_bias[:, i, :],
                state=st,
            )
            if next_states is not None:
                next_states.append(nst)
        return x, next_states


class H1024Full513SlimConditioned(H1024Full513SlimHead):
    """Locked-in Phase 3 native 44.1 kHz head (`4.65M` MACs/frame) with zero-MAC speaker sub_bias + 513-bin EQ."""

    def _run_spectral_vc(
        self,
        z: torch.Tensor,
        p_h_512: torch.Tensor,
        p_n_1024: torch.Tensor,
        vc: VoiceControls | None = None,
        up_state: torch.Tensor | None = None,
        block_states: list[torch.Tensor] | None = None,
    ):
        B, _, T = z.shape
        zn = self.in_norm(z)
        u = self.up_proj(zn).view(B, self.in_dim, 2, T).permute(0, 1, 3, 2).reshape(B, self.in_dim, 2 * T)
        u, next_up = self.up_dw(u, up_state)
        if vc is not None:
            u = u + vc.hd_sub_bias[:, :, None].to(u.dtype)
        u = self.sub_norm(u)
        S = 2 * T

        gains_raw = self.gain_proj(u).float()
        if vc is not None:
            eq = torch.cat([vc.hd_eq_h_513, vc.hd_eq_n_513], dim=-1)[:, :, None]
            gains_raw = gains_raw + eq
        gains_raw = gains_raw.clamp(-14.0, 4.0)
        base_log_gh = gains_raw[:, : self.N_BINS, :]
        base_log_gn = gains_raw[:, self.N_BINS :, :]

        anchors = self.cond_proj(u).view(B, self.COND_CH, self.N_ANCHORS, S)
        cond = torch.einsum("fa,bcas->bcfs", self.anchor_interp.to(anchors.dtype), anchors)

        s_h = 1.0 / math.sqrt(512.0)
        s_n = 1.0 / math.sqrt(1024.0)
        zeros_hf = torch.zeros((B, self.N_BINS - self.N_LF_BINS, S), dtype=torch.float32, device=z.device)
        ph_r = torch.cat([p_h_512.real * s_h, zeros_hf], dim=1)
        ph_i = torch.cat([p_h_512.imag * s_h, zeros_hf], dim=1)
        ph_lm = torch.cat(
            [torch.log(torch.sqrt((p_h_512.real * s_h).square() + (p_h_512.imag * s_h).square() + 1e-8) + 1e-4) * 0.25, zeros_hf],
            dim=1,
        )
        pn_r = p_n_1024.real * s_n
        pn_i = p_n_1024.imag * s_n
        pn_lm = torch.log(torch.sqrt(pn_r.square() + pn_i.square() + 1e-8) + 1e-4) * 0.25

        extra = torch.stack(
            [ph_r, ph_i, ph_lm, pn_r, pn_i, pn_lm, base_log_gh * 0.25, base_log_gn * 0.25], dim=1
        ).to(cond.dtype)

        h = self.spec_in(torch.cat([cond, extra], dim=1)) + self.freq_pos[None, :, :, None].to(cond.dtype)
        next_bs = [] if block_states is not None else None
        for i, blk in enumerate(self.blocks):
            st_i = None if block_states is None else block_states[i]
            h, nst = blk(h, st_i)
            if next_bs is not None:
                next_bs.append(nst)
        h = self.out_norm(h.reshape(B, self.c_mid, self.N_BINS * S)).reshape(B, self.c_mid, self.N_BINS, S)
        out = self.phase_out(h).float()

        dlog_gh = 3.0 * torch.tanh(out[:, 0, : self.N_LF_BINS] / 3.0)
        dlog_gn = 1.5 * torch.tanh(out[:, 1, :] / 1.5)
        log_gh_lf = (base_log_gh[:, : self.N_LF_BINS, :] + dlog_gh).clamp(-12.0, 4.0)
        log_gn = (base_log_gn + dlog_gn).clamp(-14.0, 4.0)

        log_gn_pad = F.pad(log_gn.transpose(1, 2), (1, 1), mode="replicate")
        log_gn = (0.25 * log_gn_pad[:, :, :-2] + 0.5 * log_gn_pad[:, :, 1:-1] + 0.25 * log_gn_pad[:, :, 2:]).transpose(1, 2)

        g_h_lf = torch.exp(log_gh_lf).clone()
        g_h_lf[:, -1, :] = 0.0
        g_n_full = torch.exp(log_gn)

        sr = self.static_rot_h.float()
        sr_norm = torch.sqrt(sr[0].square() + sr[1].square() + 1e-8)
        sr_c = torch.complex(sr[0] / sr_norm, sr[1] / sr_norm)[None, :, None]

        a_h = out[:, 2, : self.N_LF_BINS]
        a_n = 0.25 * torch.tanh(out[:, 3, :])
        rh_lf = (self._cayley_unit(a_h) * sr_c).clone()
        rn_full = self._cayley_unit(a_n).clone()
        rh_lf[:, 0, :] = torch.complex(rh_lf[:, 0, :].real.sign(), torch.zeros_like(rh_lf[:, 0, :].imag))
        rh_lf[:, -1, :] = torch.complex(rh_lf[:, -1, :].real.sign(), torch.zeros_like(rh_lf[:, -1, :].imag))
        rn_full[:, 0, :] = torch.complex(rn_full[:, 0, :].real.sign(), torch.zeros_like(rn_full[:, 0, :].imag))
        rn_full[:, -1, :] = torch.complex(rn_full[:, -1, :].real.sign(), torch.zeros_like(rn_full[:, -1, :].imag))

        y_lf = (2.0 * g_h_lf * rh_lf) * p_h_512 + (g_n_full[:, : self.N_LF_BINS] * rn_full[:, : self.N_LF_BINS]) * p_n_1024[:, : self.N_LF_BINS]
        y_hf = (g_n_full[:, self.N_LF_BINS :] * rn_full[:, self.N_LF_BINS :]) * p_n_1024[:, self.N_LF_BINS :]
        y_spec = torch.cat([y_lf, y_hf], dim=1)
        return y_spec, g_h_lf, g_n_full, rh_lf, rn_full, next_up, next_bs

    def forward_conditioned(
        self,
        z: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        vc: VoiceControls,
        src_state: SourceState44k | None = None,
        return_gains: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        harm_22k, noise_44k, _ = synthesize_harmonic22k_and_noise44k(f0_hz, voiced, seeds, state=src_state)
        p_h = CausalHannSTFT512Hop128.analysis_full(harm_22k)
        p_n = CausalHannSTFT1024Hop256.analysis_full(noise_44k)
        y_spec, g_h, g_n, rh, rn, _, _ = self._run_spectral_vc(z, p_h, p_n, vc=vc, up_state=None, block_states=None)

        B = harm_22k.shape[0]
        zeros_22k = torch.zeros((B, 384), dtype=harm_22k.dtype, device=harm_22k.device)
        zeros_44k = torch.zeros((B, 768), dtype=noise_44k.dtype, device=noise_44k.device)
        htail = F.pad(harm_22k, (384, 0))[:, -384:]
        ntail = F.pad(noise_44k, (768, 0))[:, -768:]
        eos_h, _ = CausalHannSTFT512Hop128.analysis_step(zeros_22k, htail)
        eos_n, _ = CausalHannSTFT1024Hop256.analysis_step(zeros_44k, ntail)
        eos_specs = self._compose_eos(g_h[:, :, -1:], g_n[:, :, -1:], rh[:, :, -1:], rn[:, :, -1:], eos_h, eos_n)
        pcm = CausalHannSTFT1024Hop256.synthesis_full(y_spec, eos_specs=eos_specs)
        if return_gains:
            return pcm.unsqueeze(1), g_h, g_n
        return pcm.unsqueeze(1)

    def stream_step_conditioned(
        self,
        z_chunk: torch.Tensor,
        f0_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        seeds: list[int],
        vc: VoiceControls,
        st: Head44kState,
    ) -> tuple[torch.Tensor, Head44kState]:
        harm_22k, noise_44k, next_src = synthesize_harmonic22k_and_noise44k(f0_chunk, v_chunk, seeds, state=st.src)
        p_h, next_ht = CausalHannSTFT512Hop128.analysis_step(harm_22k, st.harm_tail_22k)
        p_n, next_nt = CausalHannSTFT1024Hop256.analysis_step(noise_44k, st.noise_tail_44k)
        y_spec, g_h, g_n, rh, rn, next_up, next_bs = self._run_spectral_vc(z_chunk, p_h, p_n, vc=vc, up_state=st.up_state, block_states=st.block_states)
        pcm, next_ola, next_primes = CausalHannSTFT1024Hop256.synthesis_step(y_spec, st.ola_buf, st.ola_primes)
        return pcm.unsqueeze(1), Head44kState(
            src=next_src,
            harm_tail_22k=next_ht,
            noise_tail_44k=next_nt,
            up_state=next_up,
            block_states=next_bs,
            ola_buf=next_ola,
            ola_primes=next_primes,
            last_gh=g_h[:, :, -1:].detach().clone(),
            last_gn=g_n[:, :, -1:].detach().clone(),
            last_rh=rh[:, :, -1:].detach().clone(),
            last_rn=rn[:, :, -1:].detach().clone(),
        )


class RuneVoxV8Base(nn.Module):
    """Complete native 44.1 kHz Multi-Speaker RuneVox Base + Plug-In `.rvvoice` Voice Architecture."""

    def __init__(self, num_train_speakers: int = 64, planner_dropout: float = 0.08, acoustic_dropout: float = 0.05):
        super().__init__()
        self.num_train_speakers = int(num_train_speakers)
        self.input_lookahead = 1
        # Regularized speaker tables (unit-Gaussian prior, tiny nonzero init)
        self.spk_plan_emb = nn.Embedding(num_train_speakers, S_PLAN_DIM)
        self.spk_ac_emb = nn.Embedding(num_train_speakers, S_AC_DIM)
        nn.init.normal_(self.spk_plan_emb.weight, std=0.05)
        nn.init.normal_(self.spk_ac_emb.weight, std=0.05)

        self.cond = SpeakerConditionerV8(S_PLAN_DIM, S_AC_DIM)
        self.planner = PhonePlannerV8(dropout=planner_dropout)
        self.adapter = AcousticPhoneAdapterV8(dropout=acoustic_dropout)
        self.trunk = UnifiedCausalTrunkV8(in_dim=200, dim=TRUNK_DIM, exp=TRUNK_EXP, dropout=acoustic_dropout)
        self.head = H1024Full513SlimConditioned(in_dim=TRUNK_DIM)

    def speaker_controls(self, spk_ids: torch.Tensor, noise_std: float = 0.0) -> tuple[VoiceControls, torch.Tensor, torch.Tensor]:
        s_plan = self.spk_plan_emb(spk_ids)
        s_ac = self.spk_ac_emb(spk_ids)
        if self.training and noise_std > 0.0:
            s_plan = s_plan + torch.randn_like(s_plan) * noise_std
            s_ac = s_ac + torch.randn_like(s_ac) * noise_std
        return self.cond(s_plan, s_ac), s_plan, s_ac

    def shift_frame_input_lookahead(self, frame_in_cf: torch.Tensor) -> torch.Tensor:
        L = self.input_lookahead
        if L <= 0 or frame_in_cf.shape[-1] <= 1:
            return frame_in_cf
        T = frame_in_cf.shape[-1]
        if L >= T:
            return frame_in_cf[:, :, -1:].expand(-1, -1, T).contiguous()
        return torch.cat([frame_in_cf[:, :, L:], frame_in_cf[:, :, -1:].expand(-1, -1, L)], dim=-1).contiguous()

    @staticmethod
    def shared_physical_prosody_features(
        voiced: torch.Tensor,
        f0_st: torch.Tensor,
        log_rms: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert physical F0 (st) and log-RMS into GLOBAL shared trunk coordinates + HarmOsc Hz."""
        v = voiced.float().clamp(0.0, 1.0)
        f0_std = ((f0_st.float() - GLOBAL_F0_MEAN_ST) / GLOBAL_F0_STD_ST) * v
        rms_std = (log_rms.float() - GLOBAL_RMS_MEAN) / GLOBAL_RMS_STD
        pros = torch.stack([v, f0_std, rms_std], dim=-1)
        f0_hz = (float(F0_REF_HZ) * torch.pow(2.0, f0_st.float() / 12.0)).clamp(F0_MIN_HZ_V8, F0_MAX_HZ_V8)
        return pros, f0_hz

    def size_report(self) -> dict:
        """Exact shipped W8A8 + FP16 byte accounting for frozen `base.runevox`.

        Note: `self.cond` and `self.spk_*_emb` are training/enrollment-only; shipped `.rvvoice` packs
        carry pre-projected FP16 `VoiceControls` (~26.5 KB) directly so `base.runevox` pays 0 bytes
        for speaker projection matrices!
        """
        w8_b = fp16_b = fp32_b = 0
        for m_name, mod in (("planner", self.planner), ("adapter", self.adapter), ("trunk", self.trunk), ("head", self.head)):
            for name, p in mod.named_parameters():
                n = p.numel()
                if p.ndim == 1:
                    fp32_b += n * 4
                elif (
                    (m_name in ("planner", "adapter", "trunk") and p.ndim >= 2 and min(p.shape[:2]) >= 64 and "emb" not in name and "dw" not in name)
                    or (m_name == "head" and name in ("up_proj.weight", "gain_proj.weight", "cond_proj.weight"))
                ):
                    w8_b += n + p.shape[0] * 4
                else:
                    fp16_b += n * 2
        tier1b_scalars = (
            192 + 96 + 192 + 128
            + 192 * 3
            + 256 + TRUNK_BLOCKS * (2 * TRUNK_EXP + 2 * TRUNK_DIM)
            + 256 + 2 * HEAD_EQ_KNOTS
        )
        tier1b_kb = (tier1b_scalars * 2 + 514 * 2 + 64) / 1024.0
        return dict(
            base_w8a8_mb=round((w8_b + fp16_b + fp32_b + 16_384) / 1e6, 3),
            w8_mb=round(w8_b / 1e6, 3),
            fp16_mb=round(fp16_b / 1e6, 3),
            fp32_mb=round(fp32_b / 1e6, 3),
            head_macs_m=round(self.head.learned_macs_per_frame() / 1e6, 2),
            tier1b_rvvoice_kb=round(tier1b_kb, 1),
        )


def _run_self_tests() -> None:
    torch.manual_seed(0)
    model = RuneVoxV8Base(num_train_speakers=10, planner_dropout=0.0, acoustic_dropout=0.0).eval()
    rep = model.size_report()
    print("RuneVoxV8Base size report:", rep)
    assert rep["base_w8a8_mb"] < 6.0, f"Base too large: {rep}"

    # 1. Verify exact chunk invariance of trunk + conditioned 44.1 kHz head across arbitrary schedules + voice switch!
    B, T = 1, 15
    x = torch.randn(B, 200, T)
    f0 = torch.full((B, T), 130.0)
    v = torch.ones((B, T))
    for spk_id in (0, 3):
        vc, _, _ = model.speaker_controls(torch.tensor([spk_id]))
        with torch.inference_mode():
            z_full, _ = model.trunk(x, vc, states=None)
            y_full = model.head.forward_conditioned(z_full, f0, v, [77], vc)
            for sched in ([1] * T, [2, 3, 5, 5], [7, 1, 4, 3]):
                tr_st = model.trunk.init_state(B, x.device, x.dtype)
                hd_st = model.head.init_state(B, x.device)
                chunks = []
                cur = 0
                for cs in sched:
                    z_c, tr_st = model.trunk(x[:, :, cur : cur + cs], vc, states=tr_st)
                    yc, hd_st = model.head.stream_step_conditioned(z_c, f0[:, cur : cur + cs], v[:, cur : cur + cs], [77], vc, hd_st)
                    if yc.shape[-1] > 0:
                        chunks.append(yc)
                    cur += cs
                chunks.append(model.head.stream_flush(hd_st))
                y_str = torch.cat(chunks, dim=-1)
                err = float((y_full - y_str).abs().max().item())
                assert err < 1e-5, f"Chunk mismatch spk={spk_id} sched={sched}: {err}"

    # 2. Verify exact algebraic equivalence between runtime trunk FiLM and zero-MAC epilogue weight folding!
    vc, _, _ = model.speaker_controls(torch.tensor([2]))
    with torch.inference_mode():
        z_rt, _ = model.trunk(x, vc, states=None)
        # Fold pw1/pw2 scale into copied block weights (equivalent to W8A8 row_scale' = row_scale * scale!)
        h = model.trunk.in_proj(x) + vc.tr_in_bias[:, :, None]
        for i, blk in enumerate(model.trunk.blocks):
            hn = blk.norm(h)
            hdw, _ = blk.dwconv(hn)
            w1_fold = blk.pw1.weight * vc.tr_pw1_scale[0, i, :, None, None]
            b1_fold = vc.tr_pw1_bias[0, i]
            h1 = F.silu(F.conv1d(hdw, w1_fold, b1_fold))
            w2_fold = blk.pw2.weight * vc.tr_pw2_scale[0, i, :, None, None]
            b2_fold = vc.tr_pw2_bias[0, i]
            h = h + F.conv1d(h1, w2_fold, b2_fold)
        fold_err = float((z_rt - h).abs().max().item())
        assert fold_err < 1e-5, f"Epilogue FiLM fold mismatch: {fold_err}"
    print(f"ALL RuneVoxV8Base self-tests PASSED (stream_err < 1e-5, epilogue_fold_err={fold_err:.2e})")


if __name__ == "__main__":
    _run_self_tests()
