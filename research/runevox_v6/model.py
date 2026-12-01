"""RuneVox v6 models:

1. `MelBridgeVocoderV6`: Rung 1 & Rung 2 decoupled mel-bridge challenger (`100 -> 256` + 2x causal 256/320 + head).
2. `RuneVoxV6Unified`: Flagship unified single-archive causal acoustic-to-waveform model
   (`PhonePlannerV5` + 3-pass `AcousticPhoneAdapterV5` + 8x 256/320 causal trunk + training-only aux mel head
    + two-contour unity-pitch trunk / shifted-pitch oscillator + winning waveform head).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from research.stage2_v3.features import (
    COMB_ST_MAX,
    COMB_ST_MIN,
    F0_REF_HZ,
    HOP_LENGTH,
    SAMPLE_RATE,
    allocate_group_bounded_durations,
    build_frame_expansion_indices,
    close_1frame_voicing_gaps_np,
    derive_half_phone_voicing_mask_np,
    interpolate_f0_knots_continuous_np,
    interpolate_voicing_logits_to_frames,
    is_separator_phone,
    rescale_pitch_contour_to_frames,
)
from research.stage2_v3.model import CausalDepthwiseConv1d, PITCH_RANK, RMSNorm
from research.stage2_v5.model import (
    AcousticPhoneAdapterV5,
    CausalPointwiseMLP,
    CausalStepSpec,
    DEFAULT_MAX_EXPANSION,
    MIN_F0_SPAN_ST,
    PhonePlannerV5,
    _quantize_tensor_w8_rows,
    load_v5_checkpoint_verified,
)
from research.vocos_v4.features import MEL_MEAN_12483, MEL_STD_12483, N_MELS

from .heads import build_waveform_head
from .source import F0_MAX_HZ, F0_MIN_HZ, SourceState


class MelBridgeVocoderV6(nn.Module):
    """Decoupled mel-to-waveform wrapper for Rung 1 waveform head bake-off (`+356K` MACs/frame)."""

    def __init__(self, head_name: str, dim: int = 256, exp: int = 320, n_bridge_blocks: int = 2):
        super().__init__()
        self.head_name = head_name
        self.dim = dim
        self.exp = exp
        self.register_buffer("mel_mean", torch.tensor(MEL_MEAN_12483, dtype=torch.float32)[None, :, None])
        self.register_buffer("mel_std", torch.tensor(MEL_STD_12483, dtype=torch.float32)[None, :, None])
        # Input: 100 standardized mel + 2 conditioning channels (log(f0/180), voiced) = 102
        self.in_proj = nn.Conv1d(N_MELS + 2, dim, 1, bias=False)
        self.mlps = nn.ModuleList([CausalPointwiseMLP(dim, exp) for _ in range(n_bridge_blocks)])
        self.steps = nn.ModuleList(
            [CausalStepSpec(dim, dilation=d, kernel_size=5, dropout=0.0) for d in (1, 2)[:n_bridge_blocks]]
        )
        self.head = build_waveform_head(head_name, in_dim=dim)

    def bridge_macs_per_frame(self) -> int:
        return int((N_MELS + 2) * self.dim + len(self.steps) * (self.dim * 5 + 2 * self.dim * self.exp))

    def total_learned_macs_per_frame(self) -> int:
        return self.bridge_macs_per_frame() + self.head.learned_macs_per_frame()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _encode_trunk(
        self,
        mel_raw: torch.Tensor,   # [B, 100, T]
        f0_hz: torch.Tensor,     # [B, T]
        voiced: torch.Tensor,    # [B, T]
        step_states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        m_std = (mel_raw.float() - self.mel_mean) / self.mel_std
        f0_feat = torch.log(f0_hz.float().clamp(F0_MIN_HZ, F0_MAX_HZ) / 180.0)[:, None, :]
        v_feat = voiced.float().clamp(0.0, 1.0)[:, None, :]
        xin = torch.cat([m_std, f0_feat, v_feat], dim=1).to(self.in_proj.weight.dtype)
        x0 = self.in_proj(xin)
        x = x0
        next_st = [] if step_states is not None else None
        for i, (stp, mlp) in enumerate(zip(self.steps, self.mlps, strict=True)):
            s_i = None if step_states is None else step_states[i]
            x, ns = stp(x, x0, mlp, s_i)
            if next_st is not None:
                next_st.append(ns)
        return x, next_st

    def forward(
        self,
        mel_raw: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        f0_hz_osc: torch.Tensor | None = None,
        src_state: SourceState | None = None,
    ) -> torch.Tensor:
        """Full pass -> `[B, 1, T*256]`. Optional `f0_hz_osc` lets pitch shift move ONLY the oscillator!"""
        z, _ = self._encode_trunk(mel_raw, f0_hz, voiced, None)
        osc_f0 = f0_hz if f0_hz_osc is None else f0_hz_osc
        return self.head(z, osc_f0, voiced, seeds, src_state=src_state)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> dict:
        return dict(
            bridge=[s.init_state(batch_size, device, dtype) for s in self.steps],
            head=self.head.init_state(batch_size, device, dtype),
        )

    def stream_step(
        self,
        mel_chunk: torch.Tensor,
        f0_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        seeds: list[int],
        st: dict,
        f0_osc_chunk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        z, next_b = self._encode_trunk(mel_chunk, f0_chunk, v_chunk, st["bridge"])
        osc_f0 = f0_chunk if f0_osc_chunk is None else f0_osc_chunk
        pcm, next_h = self.head.stream_step(z, osc_f0, v_chunk, seeds, st["head"])
        return pcm, dict(bridge=next_b, head=next_h)

    def stream_flush(self, st: dict) -> torch.Tensor:
        return self.head.stream_flush(st["head"])


class UnifiedCausalTrunkV6(nn.Module):
    """8x 256/320 strictly-causal acoustic trunk (reusing Stage 2 v5 block layout, zero comb table!) + training-only aux mel head."""

    DILATIONS = (1, 2, 4, 8, 1, 2, 4, 8)

    def __init__(self, in_dim: int = 200, dim: int = 256, exp: int = 320, dropout: float = 0.05):
        super().__init__()
        self.dim = dim
        self.exp = exp
        self.in_proj = nn.Conv1d(in_dim, dim, 1, bias=False)
        self.mlps = nn.ModuleList([CausalPointwiseMLP(dim, exp) for _ in range(len(self.DILATIONS))])
        self.steps = nn.ModuleList(
            [CausalStepSpec(dim, dilation=d, kernel_size=5, dropout=dropout) for d in self.DILATIONS]
        )
        # Training-only auxiliary mel readout (dropped at export -> 0 bytes / 0 MACs at inference!)
        self.aux_mel_norm = RMSNorm(dim, channel_first=True)
        self.aux_mel_proj = nn.Conv1d(dim, N_MELS, 1, bias=True)

    def learned_macs_per_frame(self) -> int:
        # With phone projection cached per phone, frame-rate input proj is 8 * 256 = 2,048 MACs/frame
        return int(8 * self.dim + len(self.DILATIONS) * (self.dim * 5 + 2 * self.dim * self.exp))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
        return [s.init_state(batch_size, device, dtype) for s in self.steps]

    def forward(
        self,
        frame_in: torch.Tensor,    # [B, 200, T]
        states: list[torch.Tensor] | None = None,
        return_aux_mel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor] | None]:
        x0 = self.in_proj(frame_in)
        x = x0
        next_st = [] if states is not None else None
        for i, (stp, mlp) in enumerate(zip(self.steps, self.mlps, strict=True)):
            s_i = None if states is None else states[i]
            x, ns = stp(x, x0, mlp, s_i)
            if next_st is not None:
                next_st.append(ns)
        aux_mel = self.aux_mel_proj(self.aux_mel_norm(x)).float() if return_aux_mel else None
        return x, aux_mel, next_st


class RuneVoxV6Unified(nn.Module):
    """Unified single-archive causal acoustic-to-waveform TTS model (PlannerV5 + AdapterV5 + UnifiedTrunk + Head)."""

    def __init__(
        self,
        head_name: str = "h512_v2_real",
        planner_dropout: float = 0.0,
        acoustic_dropout: float = 0.05,
        max_expansion: float = DEFAULT_MAX_EXPANSION,
        input_lookahead: int = 0,
    ):
        super().__init__()
        self.head_name = head_name
        self.max_expansion = float(max_expansion)
        self.input_lookahead = int(input_lookahead)
        assert self.input_lookahead >= 0
        self.planner = PhonePlannerV5(arch="untied", k_max=3, dropout=planner_dropout)
        self.adapter = AcousticPhoneAdapterV5(k_loops=3, dropout=acoustic_dropout)
        self.trunk = UnifiedCausalTrunkV6(in_dim=200, dim=256, exp=320, dropout=acoustic_dropout)
        self.head = build_waveform_head(head_name, in_dim=256)

        self.register_buffer("mel_mean", torch.tensor(MEL_MEAN_12483, dtype=torch.float32))
        self.register_buffer("mel_std", torch.tensor(MEL_STD_12483, dtype=torch.float32))
        self.register_buffer("phrase_mean", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("phrase_std", torch.ones(3, dtype=torch.float32))
        self.register_buffer("local_f0_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("local_f0_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("local_rms_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("local_rms_std", torch.tensor(1.0, dtype=torch.float32))

    def set_prosody_stats(self, stats: dict):
        dev = self.phrase_mean.device
        self.phrase_mean.copy_(torch.tensor(stats["phrase_mean"], dtype=torch.float32, device=dev))
        self.phrase_std.copy_(torch.tensor(stats["phrase_std"], dtype=torch.float32, device=dev))
        self.local_f0_mean.fill_(float(stats["local_f0_mean"]))
        self.local_f0_std.fill_(float(stats["local_f0_std"]))
        self.local_rms_mean.fill_(float(stats["local_rms_mean"]))
        self.local_rms_std.fill_(float(stats["local_rms_std"]))

    def unstandardize_phrase_register_span(self, style_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        med_f0 = style_std[:, 0].float() * self.phrase_std[0] + self.phrase_mean[0]
        log_span = (style_std[:, 1].float() * self.phrase_std[1] + self.phrase_mean[1]).clamp(-1.0, 3.5)
        span_f0 = torch.exp(log_span).clamp_min(MIN_F0_SPAN_ST)
        return med_f0, span_f0

    def shift_frame_input_lookahead(self, frame_in_cf: torch.Tensor) -> torch.Tensor:
        """Apply free input-side lookahead `L` on planner-generated `frame_in_cf` (`[B, 200, T]`).

        Because the phone planner + adapter finish before frame 0, shifting `frame_in` left by `L` frames
        (replicating the final frame) adds 0.0 ms audio latency and keeps exact chunk-vs-full parity.
        """
        L = self.input_lookahead
        if L <= 0 or frame_in_cf.shape[-1] == 0:
            return frame_in_cf
        tail = frame_in_cf[:, :, -1:].expand(-1, -1, L)
        return torch.cat([frame_in_cf[:, :, L:], tail], dim=-1)

    def load_stage2_v5_warmstart(self, s2_ckpt_path, allow_full_train: bool = False) -> dict:
        """Warm-start frozen planner, adapter, trunk (`in_proj`, `mlps`, `steps`, `aux_mel`), and prosody stats from Stage 2 v5."""
        st, _ = load_v5_checkpoint_verified(s2_ckpt_path)
        src_full = bool(st["cfg"].get("full_train", False))
        if src_full and not allow_full_train:
            raise ValueError(f"Refusing full_train Stage 2 v5 warm-start {s2_ckpt_path} into held-out pilot run")
        ema_sd = st["ema"]
        self.planner.load_state_dict({k[len("planner.") :]: v for k, v in ema_sd.items() if k.startswith("planner.")}, strict=True)
        self.adapter.load_state_dict({k[len("adapter.") :]: v for k, v in ema_sd.items() if k.startswith("adapter.")}, strict=True)
        # Load matching trunk weights (`in_proj`, `mlps`, `steps`, `out_norm->aux_mel_norm`, `env_proj->aux_mel_proj`)
        trunk_sd = {}
        for k, v in ema_sd.items():
            if not k.startswith("acoustic."):
                continue
            sub = k[len("acoustic.") :]
            if sub.startswith(("in_proj.", "mlps.", "steps.")):
                trunk_sd[sub] = v
            elif sub == "out_norm.weight":
                trunk_sd["aux_mel_norm.weight"] = v
            elif sub == "env_proj.weight":
                trunk_sd["aux_mel_proj.weight"] = v
        missing, unexpected = self.trunk.load_state_dict(trunk_sd, strict=False)
        assert not unexpected, f"Unexpected trunk keys: {unexpected}"
        # Prosody buffers
        for bname in ("phrase_mean", "phrase_std", "local_f0_mean", "local_f0_std", "local_rms_mean", "local_rms_std"):
            if bname in ema_sd:
                getattr(self, bname).copy_(ema_sd[bname].to(getattr(self, bname).device))
        return dict(src_full_train=src_full, trunk_loaded=len(trunk_sd), trunk_missing=list(missing))

    def load_head_warmstart(self, head_ckpt_path, transfer_2d_only: bool = True) -> dict:
        """Warm-start waveform head from a Rung 1 / 1.5 `MelBridgeVocoderV6` checkpoint."""
        st = torch.load(head_ckpt_path, map_location="cpu", weights_only=True)
        ema_sd = st["ema"] if "ema" in st else st["model"]
        head_sd = {k[len("head.") :]: v for k, v in ema_sd.items() if k.startswith("head.")}
        if transfer_2d_only:
            # Skip `z`-basis projections (`in_norm`, `up_proj`, `up_dw`, `sub_norm`, `gain_proj`, `cond_proj`,
            # `subgain_proj`) because Stage 2 trunk `z` has a different coordinate basis than MelBridge `z`.
            # Keep the learned 2D STFT refiner (`spec_in`, `freq_pos`, `static_rot_h`, `blocks`, `out_norm`, `phase_out`).
            skip_prefixes = ("in_norm.", "up_proj.", "up_dw.", "sub_norm.", "gain_proj.", "cond_proj.", "subgain_proj.")
            head_sd = {k: v for k, v in head_sd.items() if not k.startswith(skip_prefixes)}
        missing, unexpected = self.head.load_state_dict(head_sd, strict=False)
        assert not unexpected, f"Unexpected head keys: {unexpected}"
        return dict(head_loaded=len(head_sd), head_missing=list(missing))

    def size_report(self) -> dict:
        p_plan = sum(p.numel() for p in self.planner.parameters())
        p_ad = sum(p.numel() for p in self.adapter.parameters())
        # Exclude training-only aux_mel_* from deployed param/size counts
        p_trunk = sum(p.numel() for n, p in self.trunk.named_parameters() if not n.startswith("aux_mel"))
        p_head = sum(p.numel() for p in self.head.parameters())
        total = p_plan + p_ad + p_trunk + p_head

        w8_b, fp16_b, fp32_b = 0, 0, 0
        for mod_name, mod in (("planner", self.planner), ("adapter", self.adapter), ("trunk", self.trunk), ("head", self.head)):
            for name, p in mod.named_parameters():
                if mod_name == "trunk" and name.startswith("aux_mel"):
                    continue
                if "norm" in name and name != "final_norm.weight":
                    continue
                n = p.numel()
                if p.ndim == 1:
                    fp32_b += n * 4
                elif is_shipped_w8_param_v6(mod_name, name, p):
                    w8_b += n + p.shape[0] * 4
                else:
                    fp16_b += n * 2
        overhead = 14_000
        return dict(
            params=dict(planner=p_plan, adapter=p_ad, trunk=p_trunk, head=p_head, total=total),
            learned_macs_per_frame=self.trunk.learned_macs_per_frame() + self.head.learned_macs_per_frame(),
            w8a32_mb=round((w8_b + fp16_b + fp32_b + overhead) / 1e6, 3),
            fp16_mb=round((total * 2 + overhead) / 1e6, 3),
        )

    def init_stream_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> dict:
        return dict(
            trunk=self.trunk.init_state(batch_size, device, dtype),
            head=self.head.init_state(batch_size, device, dtype),
        )

    def stream_step(
        self,
        frame_in_chunk: torch.Tensor,   # [B, 200, C] (already lookahead-shifted if input_lookahead > 0)
        f0_osc_chunk: torch.Tensor,     # [B, C] Hz
        v_chunk: torch.Tensor,          # [B, C]
        seeds: list[int],
        st: dict,
    ) -> tuple[torch.Tensor, dict]:
        z, _, next_tr = self.trunk(frame_in_chunk, states=st["trunk"], return_aux_mel=False)
        pcm, next_hd = self.head.stream_step(z, f0_osc_chunk, v_chunk, seeds, st["head"])
        return pcm, dict(trunk=next_tr, head=next_hd)

    def stream_flush(self, st: dict) -> torch.Tensor:
        return self.head.stream_flush(st["head"])

    @torch.inference_mode()
    def synthesize_utterance(
        self,
        phones: np.ndarray,
        side_feats: np.ndarray,
        is_stress: np.ndarray,
        plan_seed: int = 42,
        phrase_temp: float = 0.35,
        plan_temp: float = 0.35,
        speed: float = 1.0,
        pitch_scale: float = 1.0,
        max_expansion: float | None = None,
        oracle_durations: np.ndarray | None = None,
        oracle_style_std: np.ndarray | None = None,
        oracle_voiced_frame: np.ndarray | None = None,
        oracle_f0_st_frame: np.ndarray | None = None,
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
            exp_dur = ctx["exp_dur"][0].cpu().numpy()
            e_lex_pred = float(ctx["e_lex_pred"][0].item())
            e_sep_pred = float(ctx["e_sep_pred"][0].item())
            if abs(float(speed) - 1.0) > 1e-4:
                cap_d = 63.0  # MAX_DURATION - 1
                sp = max(0.5, min(2.5, float(speed)))
                n_lex = int(np.sum((~stress_np) & (~sep_np)))
                n_sep = int(np.sum((~stress_np) & sep_np))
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
            durations = allocate_group_bounded_durations(exp_dur, stress_np, sep_np, e_lex_raw=e_lex, e_sep_raw=e_sep)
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
            f0_st_trunk = torch.from_numpy(f0_st_np)[None].to(dev) * v_hard
            f0_std_trunk = (
                (f0_st_trunk - float(self.local_f0_mean.item())) / max(float(self.local_f0_std.item()), 1e-4)
            ) * v_hard
        else:
            med_f0_st, span_f0_st = self.unstandardize_phrase_register_span(style_vec)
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
            f0_std_trunk, f0_st_trunk = rescale_pitch_contour_to_frames(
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

        # Two-contour formant-preserving pitch separation:
        # - Trunk sees unity-pitch `f0_std_trunk` (preserves natural vocal-tract formants!)
        # - Harmonic oscillator receives `f0_hz_osc = f0_hz_trunk * pitch_scale`
        f0_hz_trunk = float(F0_REF_HZ) * torch.pow(2.0, f0_st_trunk / 12.0)
        f0_hz_osc = (f0_hz_trunk * float(pitch_scale)).clamp(F0_MIN_HZ, F0_MAX_HZ)

        h_exp = torch.gather(h_ac, 1, p_idx.unsqueeze(-1).expand(1, T, self.adapter.out_dim))
        pros_frame = torch.stack([v_hard, f0_std_trunk, rms_frame], dim=-1)
        frame_in_cf = torch.cat([h_exp, pros_frame.to(h_exp.dtype), timing.to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
        frame_in_cf = self.shift_frame_input_lookahead(frame_in_cf)
        seeds = [p_sd]

        if chunk_sizes is None:
            z, aux_mel, _ = self.trunk(frame_in_cf, states=None, return_aux_mel=True)
            pcm = self.head(z, f0_hz_osc, v_hard, seeds)
        else:
            st = self.init_stream_state(1, dev, frame_in_cf.dtype)
            chunks = []
            cursor = 0
            c_idx = 0
            while cursor < T:
                cs = chunk_sizes[c_idx] if c_idx < len(chunk_sizes) else chunk_sizes[-1]
                c_idx += 1
                end = min(T, cursor + cs)
                yc, st = self.stream_step(frame_in_cf[:, :, cursor:end], f0_hz_osc[:, cursor:end], v_hard[:, cursor:end], seeds, st)
                if yc.shape[-1] > 0:
                    chunks.append(yc)
                cursor = end
            yf = self.stream_flush(st)
            if yf.shape[-1] > 0:
                chunks.append(yf)
            pcm = torch.cat(chunks, dim=-1)
            aux_mel = None

        return dict(
            durations=durations,
            v_hard_frame=v_hard[0].cpu().numpy(),
            f0_st_frame=f0_st_trunk[0].cpu().numpy(),
            f0_hz_osc=f0_hz_osc[0].cpu().numpy(),
            pcm=pcm,
            aux_mel_std=aux_mel,
        )


def is_shipped_w8_param_v6(mod_name: str, name: str, p: torch.Tensor) -> bool:
    if mod_name == "planner":
        return False
    if mod_name in ("adapter", "trunk"):
        return p.ndim >= 2 and p.numel() >= 16384 and "dwconv" not in name and "emb" not in name and not name.startswith("aux_mel")
    if mod_name == "head":
        return p.ndim >= 2 and p.numel() >= 16384 and ("cond_proj" in name or "up_proj" in name or "pw" in name)
    return False


def apply_w8_ptq_inplace_v6(model: RuneVoxV6Unified) -> int:
    """Simulate exact shipped W8A32+FP16 packing on `RuneVoxV6Unified` (matches `Stage2V5` + v6 head policy)."""
    n_quant = 0
    with torch.no_grad():
        ad_out_nw = model.adapter.out_norm.weight.detach().float()
        tr_in = model.trunk.in_proj.weight.data.clone()
        tr_in[:, :192, 0] = _quantize_tensor_w8_rows(tr_in[:, :192, 0].float() * ad_out_nw[None, :]).to(tr_in.dtype)
        tr_in[:, 192:, 0] = tr_in[:, 192:, 0].half().to(tr_in.dtype)
        model.trunk.in_proj.weight.data.copy_(tr_in)
        model.adapter.out_norm.weight.data.fill_(1.0)
        n_quant += 1

        for mod_name, mod in (("planner", model.planner), ("adapter", model.adapter), ("trunk", model.trunk), ("head", model.head)):
            for name, p in mod.named_parameters():
                if mod_name == "trunk" and (name == "in_proj.weight" or name.startswith("aux_mel")):
                    continue
                if mod_name == "adapter" and name == "in_proj.weight":
                    w = p.data.clone()
                    w[:, :128] = _quantize_tensor_w8_rows(w[:, :128])
                    w[:, 128:] = w[:, 128:].half().to(w.dtype)
                    p.data.copy_(w)
                    n_quant += 1
                    continue
                if is_shipped_w8_param_v6(mod_name, name, p):
                    p.data.copy_(_quantize_tensor_w8_rows(p.data))
                    n_quant += 1
                elif p.ndim >= 2:
                    p.data.copy_(p.data.half().to(p.dtype))
    return n_quant
