"""Stage 2 v5 Models:
  - PhonePlannerV5: untied (v3) | looped_fixed (K=3 w/ Sleep-style gated state & AttnRes) | looped_ponder (K=1..4 PonderNet)
  - AcousticPhoneAdapterV5: K=1 (v3) or K=3 looped ConvNeXt (dilations 1,2,4; runs once at phone rate)
  - AcousticGeneratorV5: strictly causal 1-pass frame-rate network supporting 4 bake-off variants:
      * untied_v3   : 8x 256/640 [1,2,4,8,1,2,4,8] (2.76M params, 2.99M MACs/f)
      * untied_slim : 8x 256/320 [1,2,4,8,1,2,4,8] (1.45M params, 1.66M MACs/f)
      * tied_4x2    : 4x 256/640 shared x2 [1,2,4,8,1,2,4,8] + untied dw/norm/gate + input reinjection (1.45M params, 2.97M MACs/f)
      * tied_2x3    : 2x 256/768 shared ABABAB [1,2,4,8,2,1] + untied dw/norm/FiLM/gate + AttnRes-lite (0.94M params, 2.73M MACs/f)
  - Zero per-frame acoustic noise; exact <= 1e-5 streaming parity across all chunk schedules.
"""
import copy
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from research.stage2_v3.features import (
    MAX_DURATION,
    MIN_F0_SPAN_ST,
    N_MELS,
    SIDE_FEAT_DIM,
    VOCAB_SIZE,
    allocate_group_bounded_durations,
    build_frame_expansion_indices,
    close_1frame_voicing_gaps_np,
    derive_half_phone_voicing_mask_np,
    interpolate_f0_knots_continuous_np,
    interpolate_voicing_logits_to_frames,
    is_separator_phone,
    rescale_pitch_contour_to_frames,
    unstandardize_for_v4,
)
from research.stage2_v3.model import (
    CausalDepthwiseConv1d,
    CausalFreqPost2d,
    ContextualPhraseAndBudgetHeadV3,
    HarmonicCombEmbeddingV3,
    ModelEMA,
    PITCH_RANK,
    RMSNorm,
    RoPEAttentionBlock,
    SymmetricConvNeXtBlock,
    _apply_rope,
)

DEFAULT_MAX_EXPANSION = 4.0


class SharedMLPConvNeXtPass(nn.Module):
    """Per-pass lightweight wrapper (untied dw + norm + gate) around a shared SymmetricConvNeXt pointwise MLP."""

    def __init__(self, dim: int = 128, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.10):
        super().__init__()
        self.norm = RMSNorm(dim, channel_first=True)
        pad = ((kernel_size - 1) * dilation) // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim, bias=False)
        self.res_gate = nn.Parameter(torch.ones(dim))
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x_cf: torch.Tensor, mask_cf: torch.Tensor, pw1: nn.Conv1d, pw2: nn.Conv1d
    ) -> torch.Tensor:
        h = self.norm(x_cf) * mask_cf
        h = self.dwconv(h) * mask_cf
        h = pw2(F.silu(pw1(h)))
        return (x_cf + self.drop(h) * self.res_gate[None, :, None]) * mask_cf


class SharedRoPEPass(nn.Module):
    """Per-pass norms + gates wrapping shared RoPEAttentionBlock projection weights."""

    def __init__(self, dim: int = 128, dropout: float = 0.10):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.attn_gate = nn.Parameter(torch.ones(dim))
        self.ff_gate = nn.Parameter(torch.ones(dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, phone_mask: torch.Tensor, shared: RoPEAttentionBlock) -> torch.Tensor:
        B, P, D = x.shape
        m = phone_mask[:, :, None].to(x.dtype)
        h = self.norm1(x)
        qkv = shared.qkv(h).view(B, P, 3, shared.heads, shared.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = _apply_rope(q, k)

        scale = 1.0 / math.sqrt(float(shared.head_dim))
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        scores = scores.masked_fill(~phone_mask[:, None, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, P, D)
        x = (x + self.drop(shared.out_proj(ctx)) * self.attn_gate) * m

        h2 = self.norm2(x)
        x = (x + self.drop(shared.ff2(F.silu(shared.ff1(h2)))) * self.ff_gate) * m
        return x


class PhonePlannerV5(nn.Module):
    """Phone planner supporting untied (v3), looped_fixed (K=3), and looped_ponder (K=1..4) backbones."""

    LOCAL_OUT_DIM = 3 + 2 + 2 * (1 + PITCH_RANK + 1)  # 17

    def __init__(
        self,
        arch: str = "untied",
        dim: int = 128,
        expansion: int = 384,
        k_max: int = 3,
        dropout: float = 0.10,
        halt_threshold: float = 0.50,
    ):
        super().__init__()
        if arch not in ("untied", "looped_fixed", "looped_ponder"):
            raise ValueError(f"Unsupported planner arch: {arch!r}")
        self.arch = arch
        self.dim = dim
        self.k_max = int(k_max)
        self.halt_threshold = float(halt_threshold)

        self.emb = nn.Embedding(VOCAB_SIZE, dim, padding_idx=0)
        self.side_proj = nn.Linear(SIDE_FEAT_DIM, dim, bias=False)

        if arch == "untied":
            self.conv_blocks = nn.ModuleList(
                [SymmetricConvNeXtBlock(dim, expansion, kernel_size=5, dilation=d, dropout=dropout) for d in (1, 2)]
            )
            self.attn_blocks = nn.ModuleList(
                [RoPEAttentionBlock(dim, heads=4, expansion=expansion, dropout=dropout) for _ in range(2)]
            )
        else:
            # Shared 1-Conv + 1-RoPE core with per-pass untied dwconv/norms/gates + Sleep-style GRU retention gate
            self.core_pw1 = nn.Conv1d(dim, expansion, 1, bias=False)
            self.core_pw2 = nn.Conv1d(expansion, dim, 1, bias=False)
            self.core_attn = RoPEAttentionBlock(dim, heads=4, expansion=expansion, dropout=dropout)
            # Clear unused internal norms on shared RoPE block so they aren't dead params
            self.core_attn.norm1 = nn.Identity()
            self.core_attn.norm2 = nn.Identity()

            dils = [1, 2, 2, 2][: self.k_max]
            while len(dils) < self.k_max:
                dils.append(2)
            self.pass_convs = nn.ModuleList(
                [SharedMLPConvNeXtPass(dim, kernel_size=5, dilation=d, dropout=dropout) for d in dils]
            )
            self.pass_attns = nn.ModuleList([SharedRoPEPass(dim, dropout=dropout) for _ in range(self.k_max)])
            self.pass_emb = nn.Parameter(torch.zeros(self.k_max, dim))
            nn.init.normal_(self.pass_emb, std=0.02)
            self.in_reinj = nn.Parameter(torch.full((self.k_max, dim), 0.15))

            # Sleep-style GRU retention gate: h <- (1 - alpha) * h_new + alpha * h_prev
            self.ret_gate = nn.Linear(2 * dim, dim, bias=True)
            nn.init.zeros_(self.ret_gate.weight)
            nn.init.constant_(self.ret_gate.bias, -1.5)  # start near alpha=0.18 (mostly accept new pass, keep 18% old)

            # AttnRes-lite depth readout over [h_0, h_1, ..., h_k]
            self.depth_logits = nn.Parameter(torch.zeros(self.k_max, self.k_max + 1))
            with torch.no_grad():
                for k in range(self.k_max):
                    self.depth_logits[k, k + 1] = 2.0  # start favoring latest pass

            if arch == "looped_ponder":
                self.halt_fc1 = nn.Linear(3 * dim + 1, 32, bias=True)
                self.halt_fc2 = nn.Linear(32, 1, bias=True)
                nn.init.constant_(self.halt_fc2.bias, -0.8)

        self.final_norm = RMSNorm(dim)
        self.dur_fc1 = nn.Linear(dim, dim, bias=False)
        self.dur_drop = nn.Dropout(dropout)
        self.dur_proj = nn.Linear(dim, MAX_DURATION, bias=False)
        self.register_buffer("dur_values", torch.arange(1, MAX_DURATION + 1, dtype=torch.float32), persistent=False)

        self.phrase_budget_head = ContextualPhraseAndBudgetHeadV3(dim, dropout=dropout)

        self.pros_fc1 = nn.Linear(dim, dim, bias=False)
        self.style_proj = nn.Linear(3, dim, bias=False)
        self.pros_drop = nn.Dropout(dropout)
        self.local_proj = nn.Linear(dim, self.LOCAL_OUT_DIM, bias=False)

    def _heads_from_h(
        self,
        h_phone: torch.Tensor,
        side_feats: torch.Tensor,
        phone_mask: torch.Tensor,
        phone_lens: torch.Tensor,
        is_stress: torch.Tensor,
        is_sep: torch.Tensor,
    ) -> dict:
        m = phone_mask[:, :, None].to(h_phone.dtype)
        dur_h = self.dur_drop(F.silu(self.dur_fc1(h_phone))) * m
        dur_logits = self.dur_proj(dur_h).float()
        probs = torch.softmax(dur_logits, dim=-1)
        exp_dur = (probs * self.dur_values[None, None, :]).sum(dim=-1)
        exp_dur = torch.where(is_stress, torch.ones_like(exp_dur), exp_dur) * phone_mask.float()
        pb = self.phrase_budget_head(h_phone, exp_dur, phone_mask, phone_lens, is_stress, is_sep, side_feats)
        pros_base = self.pros_fc1(h_phone) * m
        return dict(h_phone=h_phone, pros_base=pros_base, dur_logits=dur_logits, exp_dur=exp_dur, **pb)

    def _halt_logit(self, h: torch.Tensor, phone_mask: torch.Tensor, phone_lens: torch.Tensor) -> torch.Tensor:
        B = h.shape[0]
        m = phone_mask[:, :, None].float()
        denom = m.sum(dim=1).clamp_min(1.0)
        hf = h.float()
        mean_h = (hf * m).sum(dim=1) / denom
        var_h = (((hf - mean_h[:, None, :]) ** 2) * m).sum(dim=1) / denom
        std_h = torch.sqrt(var_h.clamp_min(1e-6))
        last_idx = (phone_lens - 1).clamp_min(0)
        last_h = hf[torch.arange(B, device=h.device), last_idx]
        log_p = (torch.log(phone_lens.float().clamp_min(1.0)) / math.log(256.0))[:, None]
        feat = torch.cat([mean_h, std_h, last_h, log_p], dim=-1).to(self.halt_fc1.weight.dtype)
        return self.halt_fc2(F.silu(self.halt_fc1(feat))).squeeze(-1).float()

    def _run_looped_states(
        self, phones: torch.Tensor, side_feats: torch.Tensor, phone_mask: torch.Tensor
    ) -> list[torch.Tensor]:
        m = phone_mask[:, :, None].to(self.emb.weight.dtype)
        m_cf = phone_mask[:, None, :].to(self.emb.weight.dtype)
        x0 = (self.emb(phones) + self.side_proj(side_feats.to(self.emb.weight.dtype))) * m
        history = [x0]
        h = x0
        outs = []
        for k in range(self.k_max):
            h_in = (h + self.in_reinj[k] * x0 + self.pass_emb[k]) * m if k > 0 else (h + self.pass_emb[k]) * m
            h_cf = self.pass_convs[k](h_in.transpose(1, 2), m_cf, self.core_pw1, self.core_pw2)
            h_cand = self.pass_attns[k](h_cf.transpose(1, 2), phone_mask, self.core_attn)
            alpha = torch.sigmoid(self.ret_gate(torch.cat([h_cand, h], dim=-1)))
            h = ((1.0 - alpha) * h_cand + alpha * h) * m
            history.append(h)
            # AttnRes-lite weighted mix over history[0..k+1]
            w = torch.softmax(self.depth_logits[k, : k + 2].float(), dim=0).to(h.dtype)
            h_mix = sum(w[j] * history[j] for j in range(k + 2))
            outs.append(self.final_norm(h_mix) * m)
        return outs

    def encode_context(
        self,
        phones: torch.Tensor,
        side_feats: torch.Tensor,
        phone_mask: torch.Tensor,
        phone_lens: torch.Tensor,
        is_stress: torch.Tensor,
        is_sep: torch.Tensor,
        return_all_exits: bool = False,
    ) -> dict:
        m = phone_mask[:, :, None].to(self.emb.weight.dtype)
        m_cf = phone_mask[:, None, :].to(self.emb.weight.dtype)

        if self.arch == "untied":
            x = (self.emb(phones) + self.side_proj(side_feats.to(self.emb.weight.dtype))) * m
            xcf = x.transpose(1, 2)
            for blk in self.conv_blocks:
                xcf = blk(xcf, m_cf)
            x = xcf.transpose(1, 2)
            for blk in self.attn_blocks:
                x = blk(x, phone_mask)
            h_phone = self.final_norm(x) * m
            return self._heads_from_h(h_phone, side_feats, phone_mask, phone_lens, is_stress, is_sep)

        states = self._run_looped_states(phones, side_feats, phone_mask)
        if self.arch == "looped_fixed":
            return self._heads_from_h(states[-1], side_feats, phone_mask, phone_lens, is_stress, is_sep)

        # looped_ponder: compute halting distribution across k = 0..k_max-1
        B = phones.shape[0]
        lam_list = []
        for k in range(self.k_max - 1):
            lam_list.append(torch.sigmoid(self._halt_logit(states[k], phone_mask, phone_lens)).clamp(1e-4, 1.0 - 1e-4))
        lam_list.append(torch.ones((B,), device=phones.device, dtype=torch.float32))

        rem = torch.ones((B,), device=phones.device, dtype=torch.float32)
        p_exits = []
        for k in range(self.k_max):
            pk = rem * lam_list[k] if k < self.k_max - 1 else rem
            p_exits.append(pk)
            rem = rem * (1.0 - lam_list[k])
        p_halt = torch.stack(p_exits, dim=-1)  # [B, K_MAX]

        if return_all_exits:
            exits = [
                self._heads_from_h(states[k], side_feats, phone_mask, phone_lens, is_stress, is_sep)
                for k in range(self.k_max)
            ]
            return dict(exits=exits, p_halt=p_halt)

        # Deterministic CDF exit per utterance
        cdf = torch.cumsum(p_halt, dim=-1)
        hit = cdf >= self.halt_threshold
        exit_idx = torch.argmax(hit.to(torch.int64), dim=-1)  # [B] in 0..k_max-1
        # Gather selected hidden state per utterance
        stacked = torch.stack(states, dim=1)  # [B, K, P, D]
        sel_h = stacked[torch.arange(B, device=phones.device), exit_idx]
        res = self._heads_from_h(sel_h, side_feats, phone_mask, phone_lens, is_stress, is_sep)
        res["p_halt"] = p_halt
        res["exit_k"] = (exit_idx + 1).float()
        return res

    def decode_local_prosody(self, pros_base: torch.Tensor, style_vec: torch.Tensor, phone_mask: torch.Tensor) -> dict:
        B, P, _ = pros_base.shape
        m = phone_mask[:, :, None].to(pros_base.dtype)
        sty = self.style_proj(style_vec.to(pros_base.dtype))[:, None, :]
        loc = self.local_proj(self.pros_drop(F.silu(pros_base + sty)) * m).float()
        v_knots = loc[:, :, 0:3]
        rms_knots = loc[:, :, 3:5]
        f0_a = loc[:, :, 5:7]
        f0_B = loc[:, :, 7 : 7 + 2 * PITCH_RANK].view(B, P, 2, PITCH_RANK)
        f0_sigma = F.softplus(loc[:, :, 7 + 2 * PITCH_RANK : 9 + 2 * PITCH_RANK]) + 0.05
        return dict(v_knots=v_knots, rms_knots=rms_knots, f0_a=f0_a, f0_B=f0_B, f0_sigma=f0_sigma)


class AcousticPhoneAdapterV5(nn.Module):
    """Phone-rate adapter (K=1 matches v3; K=3 loops shared ConvNeXt MLP w/ untied dil=(1,2,4) dwconv for +/-14 phone RF)."""

    def __init__(
        self,
        in_phone_dim: int = 128,
        emb_dim: int = 64,
        out_dim: int = 192,
        expansion: int = 384,
        k_loops: int = 1,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.k_loops = int(k_loops)
        self.ac_emb = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=0)
        self.in_proj = nn.Linear(in_phone_dim + emb_dim + SIDE_FEAT_DIM, out_dim, bias=False)
        if self.k_loops == 1:
            self.block = SymmetricConvNeXtBlock(out_dim, expansion, kernel_size=5, dilation=1, dropout=dropout)
        else:
            dils = (1, 2, 4)[: self.k_loops]
            self.pw1 = nn.Conv1d(out_dim, expansion, 1, bias=False)
            self.pw2 = nn.Conv1d(expansion, out_dim, 1, bias=False)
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
    ) -> torch.Tensor:
        dtype = self.ac_emb.weight.dtype
        m = phone_mask[:, :, None].to(dtype)
        m_cf = phone_mask[:, None, :].to(dtype)
        x = torch.cat([h_phone_detached.detach().to(dtype), self.ac_emb(phones), side_feats.to(dtype)], dim=-1)
        x = self.in_proj(x) * m
        xcf = x.transpose(1, 2)
        if self.k_loops == 1:
            xcf = self.block(xcf, m_cf)
        else:
            for pblk in self.passes:
                xcf = pblk(xcf, m_cf, self.pw1, self.pw2)
        return self.out_norm(xcf.transpose(1, 2)) * m


class CausalPointwiseMLP(nn.Module):
    """Shared or unshared 1x1 ConvNeXt channel mixer (99.5% of CausalConvNeXtBlock weights)."""

    def __init__(self, dim: int = 256, expansion: int = 640):
        super().__init__()
        self.pw1 = nn.Conv1d(dim, expansion, 1, bias=False)
        self.pw2 = nn.Conv1d(expansion, dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.pw2(F.silu(self.pw1(h)))


class CausalStepSpec(nn.Module):
    """Per-position causal depthwise conv + RMSNorm + optional FiLM/gate/input-reinjection for one unrolled step."""

    def __init__(
        self,
        dim: int,
        dilation: int,
        kernel_size: int = 5,
        use_film: bool = False,
        use_gate: bool = False,
        use_reinj: bool = False,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.norm = RMSNorm(dim, channel_first=True)
        self.dwconv = CausalDepthwiseConv1d(dim, kernel_size=kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.use_film = use_film
        self.use_gate = use_gate
        self.use_reinj = use_reinj
        if use_film:
            self.film_scale = nn.Parameter(torch.ones(dim))
            self.film_shift = nn.Parameter(torch.zeros(dim))
        if use_gate:
            self.res_gate = nn.Parameter(torch.ones(dim))
        if use_reinj:
            self.reinj_scale = nn.Parameter(torch.zeros(dim))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.dwconv.init_state(batch_size, device, dtype)

    def forward(
        self,
        x: torch.Tensor,
        x0: torch.Tensor,
        mlp: CausalPointwiseMLP,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        xin = x + self.reinj_scale[None, :, None] * x0 if self.use_reinj else x
        h = self.norm(xin)
        if self.use_film:
            h = h * self.film_scale[None, :, None] + self.film_shift[None, :, None]
        h, new_state = self.dwconv(h, state)
        h = mlp(h)
        if self.use_gate:
            h = h * self.res_gate[None, :, None]
        return x + self.drop(h), new_state


class AcousticGeneratorV5(nn.Module):
    """Strictly causal 1-pass acoustic mel generator supporting untied_v3, untied_slim, tied_4x2, and tied_2x3."""

    ARCH_CONFIGS = {
        "untied_v3": dict(dim=256, exp=640, dilations=(1, 2, 4, 8, 1, 2, 4, 8), mlp_map=(0, 1, 2, 3, 4, 5, 6, 7), film=False, gate=False, reinj=False, attnres=False),
        "untied_slim": dict(dim=256, exp=320, dilations=(1, 2, 4, 8, 1, 2, 4, 8), mlp_map=(0, 1, 2, 3, 4, 5, 6, 7), film=False, gate=False, reinj=False, attnres=False),
        "tied_4x2": dict(dim=256, exp=640, dilations=(1, 2, 4, 8, 1, 2, 4, 8), mlp_map=(0, 1, 2, 3, 0, 1, 2, 3), film=True, gate=True, reinj=True, attnres=False),
        "tied_2x3": dict(dim=256, exp=768, dilations=(1, 2, 4, 8, 2, 1), mlp_map=(0, 1, 0, 1, 0, 1), film=True, gate=True, reinj=True, attnres=True),
    }

    def __init__(self, arch: str = "tied_4x2", in_dim: int = 200, dropout: float = 0.05):
        super().__init__()
        if arch not in self.ARCH_CONFIGS:
            raise ValueError(f"Unsupported acoustic arch: {arch!r}")
        cfg = self.ARCH_CONFIGS[arch]
        self.arch = arch
        self.dim = int(cfg["dim"])
        self.exp = int(cfg["exp"])
        self.dilations = tuple(cfg["dilations"])
        self.mlp_map = tuple(cfg["mlp_map"])
        self.use_attnres = bool(cfg["attnres"])

        n_unique = max(self.mlp_map) + 1
        self.in_proj = nn.Conv1d(in_dim, self.dim, 1, bias=False)
        self.mlps = nn.ModuleList([CausalPointwiseMLP(self.dim, self.exp) for _ in range(n_unique)])
        self.steps = nn.ModuleList(
            [
                CausalStepSpec(
                    self.dim,
                    dilation=d,
                    kernel_size=5,
                    use_film=bool(cfg["film"]),
                    use_gate=bool(cfg["gate"]),
                    use_reinj=bool(cfg["reinj"]) and (i > 0),
                    dropout=dropout,
                )
                for i, d in enumerate(self.dilations)
            ]
        )
        if self.use_attnres:
            # Per-channel convex mix over {x0, step_1..step_N}
            n_taps = len(self.dilations) + 1
            self.attnres_logits = nn.Parameter(torch.zeros(n_taps, self.dim))
            with torch.no_grad():
                self.attnres_logits[-1].fill_(2.5)

        self.out_norm = RMSNorm(self.dim, channel_first=True)
        self.env_proj = nn.Conv1d(self.dim, N_MELS, 1, bias=False)
        self.gain_proj = nn.Conv1d(self.dim, N_MELS, 1, bias=True)
        nn.init.zeros_(self.gain_proj.weight)
        nn.init.constant_(self.gain_proj.bias, -2.0)
        self.freq_post = CausalFreqPost2d(ch=16, expansion=32, k_f=5, k_t=3)
        with torch.random.fork_rng(devices=[]):
            self.comb_emb = HarmonicCombEmbeddingV3(out_dim=self.dim)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict:
        return dict(
            backbone=[st.init_state(batch_size, device, dtype) for st in self.steps],
            freq_post=self.freq_post.init_state(batch_size, device, dtype),
        )

    def forward(
        self,
        frame_in: torch.Tensor,
        f0_st: torch.Tensor,
        v_hard: torch.Tensor,
        states: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict | None]:
        comb_h, comb_ac_v = self.comb_emb(f0_st, v_hard)
        x0 = self.in_proj(frame_in) + comb_h.to(frame_in.dtype)
        x = x0

        bb_states = None if states is None else states["backbone"]
        new_bb = [] if states is not None else None
        taps = [x0] if self.use_attnres else None

        for i, step in enumerate(self.steps):
            st = None if bb_states is None else bb_states[i]
            x, nst = step(x, x0, self.mlps[self.mlp_map[i]], st)
            if new_bb is not None:
                new_bb.append(nst)
            if taps is not None:
                taps.append(x)

        if taps is not None:
            w = torch.softmax(self.attnres_logits.float(), dim=0).to(x.dtype)  # [N+1, D]
            x_out = sum(w[j][None, :, None] * taps[j] for j in range(len(taps)))
        else:
            x_out = x

        h = self.out_norm(x_out)
        env = self.env_proj(h).float()
        gain = F.softplus(self.gain_proj(h).float())
        y_base = env + gain * comb_ac_v

        fp_states = None if states is None else states["freq_post"]
        delta_2d, new_fp = self.freq_post(y_base, comb_ac_v, v_hard, states=fp_states)
        y_hat = y_base + delta_2d
        new_states = None if states is None else dict(backbone=new_bb, freq_post=new_fp)
        return y_hat, y_base, new_states


class Stage2V5Model(nn.Module):
    """Complete Stage 2 v5 deterministic acoustic TTS model."""

    def __init__(
        self,
        planner_arch: str = "untied",
        planner_k_max: int = 3,
        adapter_k: int = 1,
        acoustic_arch: str = "tied_4x2",
        planner_dropout: float = 0.10,
        acoustic_dropout: float = 0.05,
        max_expansion: float = DEFAULT_MAX_EXPANSION,
    ):
        super().__init__()
        self.max_expansion = float(max_expansion)
        self.planner = PhonePlannerV5(
            arch=planner_arch, dim=128, expansion=384, k_max=planner_k_max, dropout=planner_dropout
        )
        self.adapter = AcousticPhoneAdapterV5(
            in_phone_dim=128, emb_dim=64, out_dim=192, expansion=384, k_loops=adapter_k, dropout=acoustic_dropout
        )
        self.acoustic = AcousticGeneratorV5(arch=acoustic_arch, in_dim=200, dropout=acoustic_dropout)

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

    def size_report(self) -> dict:
        """Estimate exact parameter counts and packed `.runevox` W8A32+FP16 archive size.

        Matches `runevox-pack-v3v4 --s2-v5-w8` exactly:
        - 20 large folded adapter/acoustic pointwise matrices in per-output-row symmetric INT8 + FP32 scale
          (`adapter.h_proj`, `adapter.pw1`, `adapter.pw2`, `acoustic.in_proj_phone`, and 8x `acoustic.block.*.pw{1,2}`);
        - phone-rate planner, `adapter.emb_proj`, `adapter.side_proj`, `acoustic.in_proj_frame`,
          depthwise convs, compact `comb_std` (`[593, 100]`) + `comb_proj` (`[256, 100]`),
          `env_proj`, `gain_proj_w`, and `freq_post` 2D/3D weights in IEEE FP16;
        - 1D biases, norms, gates, and corpus stats in FP32 (~12 KB archive header/record overhead).
        """
        params = {
            mod_name: sum(p.numel() for p in mod.parameters())
            for mod_name, mod in (("planner", self.planner), ("adapter", self.adapter), ("acoustic", self.acoustic))
        }
        total_p = sum(params.values())
        w8_bytes = 0
        fp16_bytes = 0
        fp32_bytes = 0
        # Account for compact `comb_std` [593, 100] buffer stored in FP16 + 1D stats/RoPE vectors in FP32.
        comb_std_n = int(self.acoustic.comb_emb.comb_std.numel())
        fp16_bytes += comb_std_n * 2
        fp32_bytes += (16 + 3 + 3 + 1 + 1 + 100 + 100 + 100) * 4

        for mod_name, mod in (("planner", self.planner), ("adapter", self.adapter), ("acoustic", self.acoustic)):
            for name, p in mod.named_parameters():
                n = p.numel()
                if mod_name == "adapter" and name == "in_proj.weight":
                    # Export splits [192, 202] into h_proj [192, 128] (INT8), side_proj [192, 10] (FP16),
                    # and folds ac_emb [180, 64] @ in_proj[:, 128:192]^T -> adapter.emb_proj [180, 192] (FP16).
                    w8_bytes += 192 * 128 + 192 * 4
                    fp16_bytes += 192 * 10 * 2
                    continue
                if mod_name == "adapter" and name == "ac_emb.weight":
                    fp16_bytes += 180 * 192 * 2
                    continue
                if mod_name == "acoustic" and name == "in_proj.weight":
                    # Export splits [256, 200, 1] into in_proj_phone [256, 192] (INT8) + in_proj_frame [256, 8] (FP16).
                    w8_bytes += 256 * 192 + 256 * 4
                    fp16_bytes += 256 * 8 * 2
                    continue
                if mod_name == "planner" and name == "local_proj.weight":
                    # Export trims unused log-sigma rows: [19, 128] -> [15, 128] FP16.
                    fp16_bytes += 15 * 128 * 2
                    continue
                if "norm" in name and name != "final_norm.weight":
                    # Folded into adjacent conv/linear weights at export.
                    continue
                if p.ndim == 1:
                    fp32_bytes += n * 4
                elif is_shipped_w8_param(mod_name, name, p):
                    w8_bytes += n + p.shape[0] * 4
                else:
                    fp16_bytes += n * 2

        # Archive header (64 B) + ~102 records * 96 B + name table/64B alignment (~14 KB).
        archive_overhead = 14_000
        return dict(
            params=params,
            total_params=total_p,
            fp16_mb=round((total_p * 2 + comb_std_n * 2 + archive_overhead) / 1e6, 3),
            w8a32_mb=round((w8_bytes + fp16_bytes + fp32_bytes + archive_overhead) / 1e6, 3),
        )

    @torch.inference_mode()
    def synthesize_utterance(
        self,
        phones: np.ndarray,
        side_feats: np.ndarray,
        is_stress: np.ndarray,
        plan_seed: int = 42,
        phrase_temp: float = 0.35,
        plan_temp: float = 0.35,
        max_expansion: float | None = None,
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
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        cap = self.max_expansion if max_expansion is None else float(max_expansion)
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
        h_ac = self.adapter(ctx["h_phone"], p_t, s_t, p_mask)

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

        if oracle_voiced_frame is not None:
            v_hard_np = np.asarray(oracle_voiced_frame, dtype=np.float32)
            v_hard = torch.from_numpy(v_hard_np)[None].to(dev)
        else:
            v_logits_f = interpolate_voicing_logits_to_frames(loc["v_knots"], p_idx, timing[:, :, 0], phone_mask=p_mask)
            v_hard_np = close_1frame_voicing_gaps_np((v_logits_f[0] > 0.0).float().cpu().numpy())
            v_hard = torch.from_numpy(v_hard_np)[None].to(dev)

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
                max_expansion=cap,
            )

        rms_knots_np = (
            np.asarray(oracle_rms_knots_std, dtype=np.float32)
            if oracle_rms_knots_std is not None
            else loc["rms_knots"][0].cpu().numpy()
        )
        rms_frame_np = interpolate_f0_knots_continuous_np(rms_knots_np, durations, valid_2=None)
        rms_frame = torch.from_numpy(rms_frame_np)[None].to(dev)

        h_exp = torch.gather(h_ac, 1, p_idx.unsqueeze(-1).expand(1, T, self.adapter.out_dim))
        pros_frame = torch.stack([v_hard, f0_std_frame, rms_frame], dim=-1)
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
            exit_k=float(ctx["exit_k"][0].item()) if "exit_k" in ctx else float(self.planner.k_max),
        )


def is_shipped_w8_param(mod_name: str, name: str, p: torch.Tensor) -> bool:
    """Matches the exact W8A32 quantization policy in `pack_v3v4.rs` (20 large adapter/acoustic matrices)."""
    if mod_name == "planner":
        return False
    return (
        p.ndim >= 2
        and p.numel() >= 16384
        and "dwconv" not in name
        and "emb" not in name
        and "gain_proj" not in name
        and "env_proj" not in name
        and "comb_emb" not in name
    )


def _quantize_tensor_w8_rows(w: torch.Tensor) -> torch.Tensor:
    flat = w.float().reshape(w.shape[0], -1)
    scale = (flat.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
    # Match Rust `f32::round()` (ties away from zero) used in `pack_v3v4.rs`.
    # Perform the ±0.5 shift in float64 so values just below half (e.g. ±0.49999997)
    # cannot round up to ±1.0 in float32 before truncation.
    scaled = (flat * (1.0 / scale)).to(torch.float64)
    q = torch.trunc(scaled + torch.copysign(torch.full_like(scaled, 0.5), scaled)).clamp(-127.0, 127.0).to(torch.float32)
    return (q * scale).reshape_as(w).to(w.dtype)


def apply_w8_ptq_inplace(model: Stage2V5Model) -> int:
    """Simulate exact shipped W8A32 + FP16 packing (`pack_v3v4.rs`) on a `Stage2V5Model`.

    Matches export folding before quantization:
    - Folds `adapter.out_norm.weight` into `acoustic.in_proj[:, :192, 0]` before per-row INT8
      quantization (and resets `adapter.out_norm.weight` to 1.0).
    - Recomputes `acoustic.comb_ac` from the FP16-rounded `comb_std` table (matching Rust load-time
      derivation in `acoustic.rs`).
    - Quantizes all 20 large adapter/acoustic pointwise matrices to per-row symmetric INT8 and
      round-trips all remaining 2D+ matrices through IEEE FP16.
    """
    n_quant = 0
    with torch.no_grad():
        # Round comb_std to FP16 first, then re-derive comb_ac from the rounded comb_std table
        # using the exact 7-bin replicate moving average + RMS norm + taper used in Rust `acoustic.rs`.
        comb_std_q = model.acoustic.comb_emb.comb_std.half().float()
        model.acoustic.comb_emb.comb_std.copy_(comb_std_q)
        c_pad = F.pad(comb_std_q.unsqueeze(1), (3, 3), mode="replicate").squeeze(1)
        c_avg = F.avg_pool1d(c_pad.unsqueeze(1), kernel_size=7, stride=1).squeeze(1)
        c_diff = comb_std_q - c_avg
        c_scale = float(torch.sqrt(c_diff[:, :76].double().square().mean()).clamp_min(1e-5).item())
        bins = torch.arange(comb_std_q.shape[1], device=comb_std_q.device, dtype=torch.float32)
        taper = ((90.0 - bins) / 14.0).clamp(0.0, 1.0)
        model.acoustic.comb_emb.comb_ac.copy_((c_diff / c_scale) * taper[None, :])

        # Fold `adapter.out_norm.weight` into `acoustic.in_proj[:, :192, 0]` before W8 quantization
        # so per-row scales match `export.py` -> `pack_v3v4.rs`.
        ad_out_nw = model.adapter.out_norm.weight.detach().float()
        ac_in = model.acoustic.in_proj.weight.data.clone()
        ac_in[:, :192, 0] = _quantize_tensor_w8_rows(ac_in[:, :192, 0].float() * ad_out_nw[None, :]).to(ac_in.dtype)
        ac_in[:, 192:, 0] = ac_in[:, 192:, 0].half().to(ac_in.dtype)
        model.acoustic.in_proj.weight.data.copy_(ac_in)
        model.adapter.out_norm.weight.data.fill_(1.0)
        n_quant += 1

        for mod_name, mod in (("planner", model.planner), ("adapter", model.adapter), ("acoustic", model.acoustic)):
            for name, p in mod.named_parameters():
                if mod_name == "acoustic" and name == "in_proj.weight":
                    continue
                if mod_name == "adapter" and name == "in_proj.weight":
                    # h_proj [192, 128] -> W8; emb/side slices -> FP16
                    w = p.data.clone()
                    w[:, :128] = _quantize_tensor_w8_rows(w[:, :128])
                    w[:, 128:] = w[:, 128:].half().to(w.dtype)
                    p.data.copy_(w)
                    n_quant += 1
                    continue
                if is_shipped_w8_param(mod_name, name, p):
                    p.data.copy_(_quantize_tensor_w8_rows(p.data))
                    n_quant += 1
                elif p.ndim >= 2:
                    p.data.copy_(p.data.half().to(p.dtype))
    return n_quant


def load_v5_checkpoint_verified(ckpt_path) -> tuple[dict, str]:
    """Read a Stage 2 v5 checkpoint once, hash its exact bytes, deserialize safely with `weights_only=True`,
    and validate required top-level metadata."""
    import hashlib
    import io
    from pathlib import Path

    raw = Path(ckpt_path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    st = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(st, dict):
        raise ValueError(f"Checkpoint {ckpt_path} did not deserialize to a dict")
    for req in ("cfg", "ema"):
        if req not in st or not isinstance(st[req], dict):
            raise ValueError(f"Checkpoint {ckpt_path} missing required dict key '{req}'")
    cfg = st["cfg"]
    for req_cfg in ("planner_arch", "planner_k_max", "adapter_k", "acoustic_arch"):
        if req_cfg not in cfg:
            raise ValueError(f"Checkpoint {ckpt_path} cfg missing required key '{req_cfg}'")
    return st, sha
