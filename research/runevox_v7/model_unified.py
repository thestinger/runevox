"""RuneVox v7 Unified End-to-End Acoustic-to-Waveform Model (`RuneVoxV7Unified`).

Combines:
  - `PhonePlannerV7` (clean F0, A=S*L shared knots, ProsodyFlow OT-CFM, zero quantile stretching)
  - `AcousticPhoneAdapterV7` (3-loop ConvNeXt with optional h_phone decoupling A/B)
  - `UnifiedCausalTrunkV6` (8x 256/320 strictly causal ConvNeXt, L=1 lookahead)
  - `H512Hop128Head` (band-limited harmonic+noise excitation + causal 512/128 STFT/OLA)
"""
from __future__ import annotations

import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn

from research.runevox_v6.heads import build_waveform_head
from research.runevox_v6.model import UnifiedCausalTrunkV6
from research.stage2_v3.features import (
    F0_REF_HZ,
    HOP_LENGTH,
    VOCAB_SIZE,
    build_frame_expansion_indices,
    is_separator_phone,
)
from research.stage2_v3.model import RMSNorm
from research.stage2_v5.model import SharedMLPConvNeXtPass

from .features import SIDE_FEAT_DIM_V7
from .planner import PhonePlannerV7
from .quant import apply_w8_ptq_folded_inplace, is_v7_unified_w8_param
from research.runevox_v6.quant import fake_quant_sym_rows


class AcousticPhoneAdapterV7(nn.Module):
    """3-loop ConvNeXt phone-rate acoustic adapter (supports optional h_phone decoupling)."""

    def __init__(
        self,
        in_phone_dim: int = 192,
        emb_dim: int = 64,
        side_dim: int = SIDE_FEAT_DIM_V7,
        out_dim: int = 192,
        expansion: int = 384,
        k_loops: int = 3,
        dropout: float = 0.05,
        use_h_phone: bool = True,
    ):
        super().__init__()
        self.in_phone_dim = in_phone_dim if use_h_phone else 0
        self.emb_dim = emb_dim
        self.side_dim = side_dim
        self.out_dim = out_dim
        self.k_loops = int(k_loops)
        self.use_h_phone = bool(use_h_phone)

        self.ac_emb = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=0)
        self.in_proj = nn.Linear(self.in_phone_dim + emb_dim + side_dim, out_dim, bias=False)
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
        parts = []
        if self.use_h_phone:
            parts.append(h_phone_detached.detach().to(dtype))
        parts.append(self.ac_emb(phones))
        parts.append(side_feats[:, :, : self.side_dim].to(dtype))
        x = self.in_proj(torch.cat(parts, dim=-1)) * m
        xcf = x.transpose(1, 2)
        for pblk in self.passes:
            xcf = pblk(xcf, m_cf, self.pw1, self.pw2)
        return self.out_norm(xcf.transpose(1, 2)) * m


class RuneVoxV7Unified(nn.Module):
    def __init__(
        self,
        planner_head: str = "flow",
        planner_dim: int = 192,
        planner_exp: int = 512,
        planner_side_dim: int = SIDE_FEAT_DIM_V7,
        planner_flow_dim: int = 128,
        use_h_phone: bool = True,
        head_name: str = "h512_hop128",
        input_lookahead: int = 1,
        planner_dropout: float = 0.0,
        acoustic_dropout: float = 0.05,
    ):
        super().__init__()
        self.head_name = head_name
        self.input_lookahead = int(input_lookahead)
        self.use_h_phone = bool(use_h_phone)

        self.planner = PhonePlannerV7(
            head_type=planner_head,
            dim=planner_dim,
            expansion=planner_exp,
            side_dim=planner_side_dim,
            flow_dim=planner_flow_dim,
            dropout=planner_dropout,
        )
        self.adapter = AcousticPhoneAdapterV7(
            in_phone_dim=planner_dim,
            emb_dim=64,
            side_dim=planner_side_dim,
            out_dim=192,
            expansion=384,
            k_loops=3,
            dropout=acoustic_dropout,
            use_h_phone=use_h_phone,
        )
        self.trunk = UnifiedCausalTrunkV6(in_dim=200, dim=256, exp=320, dropout=acoustic_dropout)
        self.head = build_waveform_head(head_name, in_dim=256)

        self.register_buffer("local_f0_mean", torch.tensor(22.5, dtype=torch.float32))
        self.register_buffer("local_f0_std", torch.tensor(3.5, dtype=torch.float32))
        self.register_buffer("local_rms_mean", torch.tensor(-3.5, dtype=torch.float32))
        self.register_buffer("local_rms_std", torch.tensor(1.5, dtype=torch.float32))

    def set_v7_stats(self, stats: dict):
        self.planner.set_stats(stats)
        self.local_f0_mean.fill_(float(stats["local_f0_mean"]))
        self.local_f0_std.fill_(float(stats["local_f0_std"]))
        self.local_rms_mean.fill_(float(stats["local_rms_mean"]))
        self.local_rms_std.fill_(float(stats["local_rms_std"]))

    def load_v6_acoustic_warmstart(self, v6_ckpt_path: Path) -> dict:
        """Warm-start trunk + head + adapter shared weights (pw1/pw2/passes/out_norm/ac_emb) from RuneVox v6."""
        st = torch.load(v6_ckpt_path, map_location="cpu", weights_only=True)
        sd = {k.replace(".inner.", "."): v for k, v in (st["ema"] if "ema" in st else st["model"]).items()}
        tr_sd = {k[len("trunk.") :]: v for k, v in sd.items() if k.startswith("trunk.")}
        hd_sd = {k[len("head.") :]: v for k, v in sd.items() if k.startswith("head.")}
        self.trunk.load_state_dict(tr_sd, strict=True)
        self.head.load_state_dict(hd_sd, strict=True)

        # Transfer matching adapter tensors (ac_emb, pw1, pw2, passes, out_norm; in_proj dims changed so re-init cleanly)
        ad_sd = {k[len("adapter.") :]: v for k, v in sd.items() if k.startswith("adapter.") and not k.endswith("in_proj.weight")}
        missing, unexpected = self.adapter.load_state_dict(ad_sd, strict=False)
        return dict(trunk_keys=len(tr_sd), head_keys=len(hd_sd), adapter_keys=len(ad_sd), adapter_reinit=missing)

    def shift_frame_input_lookahead(self, frame_in_cf: torch.Tensor) -> torch.Tensor:
        L = self.input_lookahead
        if L <= 0 or frame_in_cf.shape[-1] <= 1:
            return frame_in_cf
        T = frame_in_cf.shape[-1]
        if L >= T:
            return frame_in_cf[:, :, -1:].expand(-1, -1, T).contiguous()
        return torch.cat([frame_in_cf[:, :, L:], frame_in_cf[:, :, -1:].expand(-1, -1, L)], dim=-1).contiguous()

    def init_stream_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict:
        return dict(
            trunk=self.trunk.init_state(batch_size, device, dtype),
            head=self.head.init_state(batch_size, device),
        )

    def stream_step(
        self,
        frame_in_cf: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        state: dict,
    ) -> tuple[torch.Tensor, dict]:
        z, _, new_tr = self.trunk(frame_in_cf, states=state["trunk"], return_aux_mel=False)
        pcm, new_hd = self.head.stream_step(z, f0_hz, voiced, seeds, state["head"])
        return pcm, dict(trunk=new_tr, head=new_hd)

    def stream_flush(self, state: dict) -> torch.Tensor:
        return self.head.stream_flush(state["head"])

    def size_report(self) -> dict:
        params = {
            m_name: sum(p.numel() for n, p in mod.named_parameters() if not (m_name == "trunk" and n.startswith("aux_mel")))
            for m_name, mod in (("planner", self.planner), ("adapter", self.adapter), ("trunk", self.trunk), ("head", self.head))
        }
        w8_b, fp16_b, fp32_b = 0, 0, 0
        for m_name, mod in (("planner", self.planner), ("adapter", self.adapter), ("trunk", self.trunk), ("head", self.head)):
            for name, p in mod.named_parameters():
                if m_name == "trunk" and name.startswith("aux_mel"):
                    continue
                n = p.numel()
                if p.ndim == 1:
                    fp32_b += n * 4
                elif is_v7_unified_w8_param(m_name, name, p):
                    w8_b += n + p.shape[0] * 4
                else:
                    fp16_b += n * 2
        overhead = 16_000
        return dict(
            params={**params, "total": sum(params.values())},
            w8a8_mb=round((w8_b + fp16_b + fp32_b + overhead) / 1e6, 3),
            planner_w8_mb=self.planner.param_count_report()["w8_mb"],
        )

    @torch.inference_mode()
    def synthesize_utterance(
        self,
        phones: np.ndarray,
        pclass: np.ndarray,
        side_feats_22: np.ndarray,
        is_stress: np.ndarray,
        plan_seed: int = 42,
        base_temp: float = 0.0,
        prosody_temp: float = 0.85,
        flow_steps: int = 4,
        speed: float = 1.0,
        pitch_scale: float = 1.0,
        base_eps: np.ndarray | None = None,
        flow_y0: np.ndarray | None = None,
        oracle_durations: np.ndarray | None = None,
        oracle_voiced_frame: np.ndarray | None = None,
        oracle_f0_st_frame: np.ndarray | None = None,
        oracle_log_rms_frame: np.ndarray | None = None,
        chunk_sizes: list[int] | None = None,
        device: torch.device | str | None = None,
    ) -> dict:
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        phones_np = np.asarray(phones, dtype=np.int64)
        pclass_np = np.asarray(pclass, dtype=np.int64)
        stress_np = np.asarray(is_stress, dtype=np.bool_)
        sep_np = is_separator_phone(phones_np)
        P = len(phones_np)

        speed_eff = float(np.clip(float(speed), 0.5, 2.5))
        pitch_eff = float(np.clip(float(pitch_scale), 0.70, 1.50))

        plan = self.planner.plan_utterance(
            phones_np, pclass_np, side_feats_22, stress_np,
            oracle_durations=oracle_durations, seed=plan_seed,
            base_temp=base_temp, prosody_temp=prosody_temp, flow_steps=flow_steps,
            speed=speed_eff, base_eps=base_eps, flow_y0=flow_y0, device=dev,
        )
        durations = plan["durations"]
        T = int(durations.sum())

        p_t = torch.from_numpy(phones_np)[None].to(dev)
        pc_t = torch.from_numpy(pclass_np)[None].to(dev)
        s_t = torch.from_numpy(np.asarray(side_feats_22, dtype=np.float32))[None].to(dev)
        pm_t = torch.ones((1, P), dtype=torch.bool, device=dev)
        pl_t = torch.tensor([P], dtype=torch.long, device=dev)
        ctx = self.planner.encode_context(p_t, pc_t, s_t, pm_t, pl_t, torch.from_numpy(stress_np)[None].to(dev), torch.from_numpy(sep_np)[None].to(dev))
        h_ac = self.adapter(ctx["h_phone"], p_t, s_t, pm_t)

        v_np = np.asarray(oracle_voiced_frame, dtype=np.float32) if oracle_voiced_frame is not None else plan["v_hard_frame"]
        f0_np = np.asarray(oracle_f0_st_frame, dtype=np.float32) if oracle_f0_st_frame is not None else plan["f0_st_frame"]
        rms_np = np.asarray(oracle_log_rms_frame, dtype=np.float32) if oracle_log_rms_frame is not None else plan["log_rms_frame"]

        v_hard = torch.from_numpy(v_np)[None].to(dev)
        f0_st_trunk = torch.from_numpy(f0_np)[None].to(dev) * v_hard
        f0_std_trunk = ((f0_st_trunk - float(self.local_f0_mean.item())) / max(float(self.local_f0_std.item()), 1e-4)) * v_hard
        rms_std = (torch.from_numpy(rms_np)[None].to(dev) - float(self.local_rms_mean.item())) / max(float(self.local_rms_std.item()), 1e-4)

        f0_hz_trunk = float(F0_REF_HZ) * torch.pow(2.0, f0_st_trunk / 12.0)
        f0_hz_osc = (f0_hz_trunk * pitch_eff).clamp(65.0, 550.0)

        p_idx_np, timing_np = build_frame_expansion_indices(durations)
        p_idx = torch.from_numpy(p_idx_np)[None].to(dev)
        timing = torch.from_numpy(timing_np)[None].to(dev)
        h_exp = torch.gather(h_ac, 1, p_idx.unsqueeze(-1).expand(1, T, self.adapter.out_dim))
        pros_frame = torch.stack([v_hard, f0_std_trunk, rms_std], dim=-1)
        frame_in_cf = torch.cat([h_exp, pros_frame.to(h_exp.dtype), timing.to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
        frame_in_cf = self.shift_frame_input_lookahead(frame_in_cf)
        seeds = [int(plan_seed)]

        if chunk_sizes is None:
            z, aux_mel, _ = self.trunk(frame_in_cf, states=None, return_aux_mel=True)
            pcm = self.head(z, f0_hz_osc, v_hard, seeds)
        else:
            st = self.init_stream_state(1, dev, frame_in_cf.dtype)
            chunks = []
            cursor, c_idx = 0, 0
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


def apply_w8_ptq_inplace_v7(model: RuneVoxV7Unified) -> int:
    return apply_w8_ptq_folded_inplace(model)
