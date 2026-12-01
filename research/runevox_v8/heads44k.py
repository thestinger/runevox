"""Two competing strictly-causal native 44.1 kHz waveform heads for RuneVox Phase 3 bakeoff:

1. `H1024Knot289Head` (Arm A — Opus + Lead synthesis):
   - Unified 1024/256 periodic-Hann STFT (`513` bins, `43.07 Hz/bin`, `17.41 ms` OLA lag).
   - 22.05 kHz HarmOsc (`<= 10.8 kHz`, `512/128` Hann -> `2 * X_512` on bins `0..255`, `0` above) +
     44.1 kHz single-hash SplitMix64 counter noise (`1024/256` Hann -> `513` bins).
   - Frequency axis `F' = 289` inside the 3x causal 2D ConvNeXt (`c_mid=24, c_exp=48`):
       - Positions `0..256`: full 43.07 Hz resolution (`0..11.025 kHz`), exact v7 geometry!
       - Positions `257..288`: 32 HF knots at 8-bin (`344.5 Hz`) spacing (`bins 264, 272, ..., 512`).
     Linear log-gain interpolation from knot 0 (shared with LF bin 256!) across `257..512` guarantees
     zero boundary seam; `r_n = 1` on HF bins `257..512` preserves natural real-time-domain noise phase.
   - ~6.0M MACs/frame, +~40 KB weights, ~21-22x RT target on Pixel 8a.

2. `H1024Full513SlimHead` (Arm B — Astra):
   - Same unified 1024/256 STFT + excitation, operating on all `513` uniform linear bins through a
     slimmed 3x causal 2D ConvNeXt (`c_mid=16, c_exp=24`, `65x8` cond anchors, 16-ch `spec_in`, no
     cepstral min-phase FFTs), rational phase rotation `R(a) = (1 - a^2 + 2ia)/(1 + a^2)` with
     bounded noise rotation (`±28 deg`) and `[1,2,1]/4` HF noise gain smoothing.
   - ~4.65M MACs/frame (fewer MACs than v7!), +~260 KB weights, ~23-25x RT target on Pixel 8a.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from research.runevox_v6.heads import Causal2DConvNeXtBlock
from research.runevox_v6.source import CausalHannSTFT512Hop128
from research.stage2_v3.model import CausalDepthwiseConv1d, RMSNorm

from .source44k import (
    CausalHannSTFT1024Hop256,
    N_BINS_44K,
    OLA_LAG_44K,
    SourceState44k,
    init_source_state_44k,
    synthesize_harmonic22k_and_noise44k,
)


@dataclass
class Head44kState:
    src: SourceState44k
    harm_tail_22k: torch.Tensor      # [B, 384]
    noise_tail_44k: torch.Tensor     # [B, 768]
    up_state: torch.Tensor
    block_states: list[torch.Tensor]
    ola_buf: torch.Tensor            # [B, 768]
    ola_primes: int
    last_gh: torch.Tensor | None
    last_gn: torch.Tensor | None
    last_rh: torch.Tensor | None
    last_rn: torch.Tensor | None


def _build_anchor_interp(n_pos: int, n_anchors: int) -> torch.Tensor:
    mat = torch.zeros((n_pos, n_anchors), dtype=torch.float32)
    for f in range(n_pos):
        pos = f * (n_anchors - 1) / float(n_pos - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n_anchors - 1)
        frac = pos - lo
        mat[f, lo] += 1.0 - frac
        mat[f, hi] += frac
    return mat


class H1024Knot289Head(nn.Module):
    """Arm A: Unified 1024/256 STFT with `F'=289` (257 full LF bins + 32 8-bin HF knots), `c_mid=24, c_exp=48`."""

    LOOKAHEAD_SAMPLES = OLA_LAG_44K
    N_LF_BINS = 257
    N_HF_KNOTS = 32
    HF_STRIDE = 8
    N_POS = N_LF_BINS + N_HF_KNOTS  # 289
    N_BINS = N_BINS_44K             # 513
    N_ANCHORS = 37                  # 33 LF + 4 HF -> 37 * 16 = 592 (divisible by 8 for W8A8!)
    COND_CH = 16

    def __init__(self, in_dim: int = 256, c_mid: int = 24, c_exp: int = 48):
        super().__init__()
        self.in_dim = in_dim
        self.c_mid = c_mid
        self.c_exp = c_exp
        self.block_specs = ((3, 7, 1, 1), (3, 7, 1, 2), (3, 7, 2, 4))
        self.n_blocks = len(self.block_specs)

        self.in_norm = RMSNorm(in_dim, channel_first=True)
        self.up_proj = nn.Conv1d(in_dim, in_dim * 2, 1, bias=False)
        self.up_dw = CausalDepthwiseConv1d(in_dim, kernel_size=3, dilation=1)
        self.sub_norm = RMSNorm(in_dim, channel_first=True)

        # Predict 257 LF harmonic log-gains + 289 (257 LF + 32 HF knot) noise log-gains = 546
        self.gain_proj = nn.Conv1d(in_dim, self.N_LF_BINS + self.N_POS, 1, bias=True)
        self.cond_proj = nn.Conv1d(in_dim, self.N_ANCHORS * self.COND_CH, 1, bias=False)
        nn.init.constant_(self.gain_proj.bias, -4.0)

        self.spec_in = nn.Conv2d(self.COND_CH + 10, c_mid, kernel_size=1, bias=True)
        self.freq_pos = nn.Parameter(torch.zeros((c_mid, self.N_POS), dtype=torch.float32))
        self.static_rot_h = nn.Parameter(torch.zeros((2, self.N_LF_BINS), dtype=torch.float32))
        with torch.no_grad():
            self.static_rot_h[0].fill_(1.0)

        self.blocks = nn.ModuleList(
            [Causal2DConvNeXtBlock(c_mid, c_exp, kt=kt, kf=kf, dt=dt, df=df) for kt, kf, dt, df in self.block_specs]
        )
        self.out_norm = RMSNorm(c_mid, channel_first=True)
        self.phase_out = nn.Conv2d(c_mid, 6, kernel_size=1, bias=True)
        nn.init.zeros_(self.phase_out.weight)
        with torch.no_grad():
            self.phase_out.bias.copy_(torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0]))

        self.register_buffer("anchor_interp", _build_anchor_interp(self.N_POS, self.N_ANCHORS), persistent=False)

        # 512-pt causal cepstral minimum-phase lifter on LF harmonic log-gain
        w_cep = torch.zeros(512, dtype=torch.float32)
        w_cep[0] = 1.0
        w_cep[1:256] = 2.0
        w_cep[256] = 1.0
        self.register_buffer("cep_lifter", w_cep, persistent=False)

        # Piecewise-linear interpolation from 33 knots [LF bin 256, HF knots 0..31 (at bins 264, 272, ..., 512)]
        # onto HF bins 257..512 (256 bins). Knot 0 is exact LF bin 256 -> built-in boundary continuity!
        hf_mat = torch.zeros((256, 33), dtype=torch.float32)
        for i in range(256):
            # bin = 257 + i; knot k is at bin 256 + 8*k
            pos = (i + 1) / float(self.HF_STRIDE)
            lo = int(math.floor(pos))
            hi = min(lo + 1, 32)
            frac = pos - lo
            hf_mat[i, lo] += 1.0 - frac
            hf_mat[i, hi] += frac
        self.register_buffer("hf_knot_interp", hf_mat, persistent=False)

    def learned_macs_per_frame(self) -> int:
        m = self.in_dim * (self.in_dim * 2)
        blk_mac = self.c_mid * 21 + 2 * self.c_mid * self.c_exp
        per_sub = (
            self.in_dim * 3
            + self.in_dim * (self.N_LF_BINS + self.N_POS + self.N_ANCHORS * self.COND_CH)
            + self.N_POS * ((self.COND_CH + 10) * self.c_mid + self.n_blocks * blk_mac + self.c_mid * 6)
        )
        return int(m + 2 * per_sub)

    def _run_spectral(
        self,
        z: torch.Tensor,          # [B, 256, T]
        p_h_512: torch.Tensor,    # [B, 257, 2*T] complex64 (22.05 kHz 512/128 STFT)
        p_n_1024: torch.Tensor,   # [B, 513, 2*T] complex64 (44.1 kHz 1024/256 STFT)
        up_state: torch.Tensor | None = None,
        block_states: list[torch.Tensor] | None = None,
    ):
        B, _, T = z.shape
        zn = self.in_norm(z)
        u = self.up_proj(zn).view(B, self.in_dim, 2, T).permute(0, 1, 3, 2).reshape(B, self.in_dim, 2 * T)
        u, next_up = self.up_dw(u, up_state)
        u = self.sub_norm(u)
        S = 2 * T

        gains_raw = self.gain_proj(u).float().clamp(-12.0, 4.0)
        base_log_gh_lf = gains_raw[:, : self.N_LF_BINS, :]          # [B, 257, S]
        base_log_gn_all = gains_raw[:, self.N_LF_BINS :, :]         # [B, 289, S]

        anchors = self.cond_proj(u).view(B, self.COND_CH, self.N_ANCHORS, S)
        cond = torch.einsum("fa,bcas->bcfs", self.anchor_interp.to(anchors.dtype), anchors)  # [B, 16, 289, S]

        # Analytical causal min-phase on LF harmonic log-gain
        cep = torch.fft.irfft(base_log_gh_lf.transpose(1, 2), n=512, dim=-1)
        phi_min = torch.fft.rfft(cep * self.cep_lifter[None, None, :], n=512, dim=-1).transpose(1, 2).imag
        mp_cos_lf = torch.cos(phi_min)
        mp_sin_lf = torch.sin(phi_min)

        # Build 10-channel spectral features across all 289 positions (LF=exact bins, HF=band-pooled noise log-mag)
        # Scale 22.05 kHz harmonic spectrum by 2.0 into 1024-pt domain, then normalize by 1/sqrt(1024) = 2/sqrt(1024) = 1/sqrt(256)
        # Equivalently match v7 feature scale: p_h_512 / sqrt(512) and p_n_1024 / sqrt(1024).
        s_h = 1.0 / math.sqrt(512.0)
        s_n = 1.0 / math.sqrt(1024.0)
        ph_r_lf, ph_i_lf = p_h_512.real * s_h, p_h_512.imag * s_h
        ph_lm_lf = torch.log(torch.sqrt(ph_r_lf.square() + ph_i_lf.square() + 1e-8) + 1e-4) * 0.25

        pn_r_lf, pn_i_lf = p_n_1024[:, : self.N_LF_BINS].real * s_n, p_n_1024[:, : self.N_LF_BINS].imag * s_n
        pn_lm_lf = torch.log(torch.sqrt(pn_r_lf.square() + pn_i_lf.square() + 1e-8) + 1e-4) * 0.25

        # Band-pooled HF noise power (32 bands of 8 bins covering bins 257..512)
        pn_hf = p_n_1024[:, self.N_LF_BINS :]  # [B, 256, S]
        pn_hf_pwr = (pn_hf.real.square() + pn_hf.imag.square()) * (s_n * s_n)
        pn_hf_band = pn_hf_pwr.view(B, self.N_HF_KNOTS, self.HF_STRIDE, S).mean(dim=2)
        pn_lm_hf = torch.log(torch.sqrt(pn_hf_band + 1e-8) + 1e-4) * 0.25

        zeros_hf = torch.zeros((B, self.N_HF_KNOTS, S), dtype=torch.float32, device=z.device)
        ph_r = torch.cat([ph_r_lf, zeros_hf], dim=1)
        ph_i = torch.cat([ph_i_lf, zeros_hf], dim=1)
        ph_lm = torch.cat([ph_lm_lf, zeros_hf], dim=1)
        pn_r = torch.cat([pn_r_lf, zeros_hf], dim=1)
        pn_i = torch.cat([pn_i_lf, zeros_hf], dim=1)
        pn_lm = torch.cat([pn_lm_lf, pn_lm_hf], dim=1)
        base_gh_pad = torch.cat([base_log_gh_lf, zeros_hf], dim=1)
        mp_cos = torch.cat([mp_cos_lf, zeros_hf], dim=1)
        mp_sin = torch.cat([mp_sin_lf, zeros_hf], dim=1)

        extra = torch.stack(
            [ph_r, ph_i, ph_lm, pn_r, pn_i, pn_lm, base_gh_pad * 0.25, base_log_gn_all * 0.25, mp_cos, mp_sin], dim=1
        ).to(cond.dtype)

        h = self.spec_in(torch.cat([cond, extra], dim=1)) + self.freq_pos[None, :, :, None].to(cond.dtype)
        next_bs = [] if block_states is not None else None
        for i, blk in enumerate(self.blocks):
            st_i = None if block_states is None else block_states[i]
            h, nst = blk(h, st_i)
            if next_bs is not None:
                next_bs.append(nst)
        h = self.out_norm(h.reshape(B, self.c_mid, self.N_POS * S)).reshape(B, self.c_mid, self.N_POS, S)
        out = self.phase_out(h).float()

        # LF harmonic + noise gains (bins 0..256)
        dlog_gh_lf = 3.0 * torch.tanh(out[:, 4, : self.N_LF_BINS] / 3.0)
        dlog_gn_all = 1.5 * torch.tanh(out[:, 5, :] / 1.5)
        log_gh_lf = (base_log_gh_lf + dlog_gh_lf).clamp(-12.0, 4.0)
        log_gn_all = (base_log_gn_all + dlog_gn_all).clamp(-14.0, 4.0)

        g_h_lf = torch.exp(log_gh_lf)
        # Zero harmonic bin 256 (11.025 kHz) so strictly band-limited 2*X_512 has zero Nyquist fold
        g_h_lf = g_h_lf.clone()
        g_h_lf[:, -1, :] = 0.0

        # Interpolate HF noise log-gains from [bin 256, 32 HF knots] -> 256 HF bins (257..512)
        knots_33 = log_gn_all[:, self.N_LF_BINS - 1 :, :]  # [B, 33, S] (index 0 = LF bin 256!)
        log_gn_hf = torch.einsum("fk,bks->bfs", self.hf_knot_interp, knots_33)  # [B, 256, S]
        g_n_full = torch.exp(torch.cat([log_gn_all[:, : self.N_LF_BINS, :], log_gn_hf], dim=1))  # [B, 513, S]

        # LF phase rotations (bins 0..256); HF noise keeps exact time-domain phase (r_n = 1 on bins 257..512)
        sr = self.static_rot_h.float()
        sr_norm = torch.sqrt(sr[0].square() + sr[1].square() + 1e-8)
        sr_c = torch.complex(sr[0] / sr_norm, sr[1] / sr_norm)[None, :, None]

        rh_re, rh_im = out[:, 0, : self.N_LF_BINS], out[:, 1, : self.N_LF_BINS]
        rn_re, rn_im = out[:, 2, : self.N_LF_BINS], out[:, 3, : self.N_LF_BINS]
        rh_norm = torch.sqrt(rh_re.square() + rh_im.square() + 1e-8)
        rn_norm = torch.sqrt(rn_re.square() + rn_im.square() + 1e-8)
        rh_lf = (torch.complex(rh_re / rh_norm, rh_im / rh_norm) * sr_c).clone()
        rn_lf = torch.complex(rn_re / rn_norm, rn_im / rn_norm).clone()
        rh_lf[:, 0, :] = torch.complex(rh_lf[:, 0, :].real.sign(), torch.zeros_like(rh_lf[:, 0, :].imag))
        rh_lf[:, -1, :] = torch.complex(rh_lf[:, -1, :].real.sign(), torch.zeros_like(rh_lf[:, -1, :].imag))
        rn_lf[:, 0, :] = torch.complex(rn_lf[:, 0, :].real.sign(), torch.zeros_like(rn_lf[:, 0, :].imag))

        # Exact 1024-pt spectral composition: Y[0..257] = 2*(g_h*r_h)*P_h512 + (g_n*r_n)*P_n1024, Y[257..513] = g_n*P_n1024
        y_lf = (2.0 * g_h_lf * rh_lf) * p_h_512 + (g_n_full[:, : self.N_LF_BINS] * rn_lf) * p_n_1024[:, : self.N_LF_BINS]
        y_hf = g_n_full[:, self.N_LF_BINS :] * p_n_1024[:, self.N_LF_BINS :]
        y_spec = torch.cat([y_lf, y_hf], dim=1)
        return y_spec, g_h_lf, g_n_full, rh_lf, rn_lf, next_up, next_bs

    def _compose_eos(
        self,
        g_h_lf: torch.Tensor,
        g_n_full: torch.Tensor,
        rh_lf: torch.Tensor,
        rn_lf: torch.Tensor,
        eos_h_512: torch.Tensor,
        eos_n_1024: torch.Tensor,
    ) -> torch.Tensor:
        y_lf = (2.0 * g_h_lf * rh_lf) * eos_h_512 + (g_n_full[:, : self.N_LF_BINS] * rn_lf) * eos_n_1024[:, : self.N_LF_BINS]
        y_hf = g_n_full[:, self.N_LF_BINS :] * eos_n_1024[:, self.N_LF_BINS :]
        return torch.cat([y_lf, y_hf], dim=1)

    def forward(
        self,
        z: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        src_state: SourceState44k | None = None,
    ) -> torch.Tensor:
        harm_22k, noise_44k, _ = synthesize_harmonic22k_and_noise44k(f0_hz, voiced, seeds, state=src_state)
        p_h = CausalHannSTFT512Hop128.analysis_full(harm_22k)
        p_n = CausalHannSTFT1024Hop256.analysis_full(noise_44k)
        y_spec, g_h, g_n, rh, rn, _, _ = self._run_spectral(z, p_h, p_n, None, None)

        B = harm_22k.shape[0]
        zeros_22k = torch.zeros((B, 384), dtype=harm_22k.dtype, device=harm_22k.device)
        zeros_44k = torch.zeros((B, 768), dtype=noise_44k.dtype, device=noise_44k.device)
        htail = F.pad(harm_22k, (384, 0))[:, -384:]
        ntail = F.pad(noise_44k, (768, 0))[:, -768:]
        eos_h, _ = CausalHannSTFT512Hop128.analysis_step(zeros_22k, htail)
        eos_n, _ = CausalHannSTFT1024Hop256.analysis_step(zeros_44k, ntail)
        eos_specs = self._compose_eos(g_h[:, :, -1:], g_n[:, :, -1:], rh[:, :, -1:], rn[:, :, -1:], eos_h, eos_n)
        pcm = CausalHannSTFT1024Hop256.synthesis_full(y_spec, eos_specs=eos_specs)
        return pcm.unsqueeze(1)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> Head44kState:
        return Head44kState(
            src=init_source_state_44k(batch_size, device),
            harm_tail_22k=torch.zeros((batch_size, 384), dtype=torch.float32, device=device),
            noise_tail_44k=torch.zeros((batch_size, 768), dtype=torch.float32, device=device),
            up_state=self.up_dw.init_state(batch_size, device, dtype),
            block_states=[b.init_state(batch_size, self.N_POS, device, dtype) for b in self.blocks],
            ola_buf=torch.zeros((batch_size, 768), dtype=torch.float32, device=device),
            ola_primes=0,
            last_gh=None,
            last_gn=None,
            last_rh=None,
            last_rn=None,
        )

    def stream_step(
        self,
        z_chunk: torch.Tensor,
        f0_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        seeds: list[int],
        st: Head44kState,
    ) -> tuple[torch.Tensor, Head44kState]:
        harm_22k, noise_44k, next_src = synthesize_harmonic22k_and_noise44k(f0_chunk, v_chunk, seeds, state=st.src)
        p_h, next_ht = CausalHannSTFT512Hop128.analysis_step(harm_22k, st.harm_tail_22k)
        p_n, next_nt = CausalHannSTFT1024Hop256.analysis_step(noise_44k, st.noise_tail_44k)
        y_spec, g_h, g_n, rh, rn, next_up, next_bs = self._run_spectral(z_chunk, p_h, p_n, st.up_state, st.block_states)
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

    def stream_flush(self, st: Head44kState) -> torch.Tensor:
        if st.ola_primes == 0 or st.last_gh is None:
            return torch.empty((st.ola_buf.shape[0], 1, 0), dtype=torch.float32, device=st.ola_buf.device)
        zeros_22k = torch.zeros_like(st.harm_tail_22k)
        zeros_44k = torch.zeros_like(st.noise_tail_44k)
        eos_h, _ = CausalHannSTFT512Hop128.analysis_step(zeros_22k, st.harm_tail_22k)
        eos_n, _ = CausalHannSTFT1024Hop256.analysis_step(zeros_44k, st.noise_tail_44k)
        eos_specs = self._compose_eos(st.last_gh, st.last_gn, st.last_rh, st.last_rn, eos_h, eos_n)
        pcm = CausalHannSTFT1024Hop256.synthesis_flush(eos_specs, st.ola_buf, st.ola_primes)
        return pcm.unsqueeze(1)


class H1024Full513SlimHead(nn.Module):
    """Arm B (Astra): All `513` uniform linear bins, slim `c_mid=16, c_exp=24`, no cepstral FFTs (~4.65M MACs/frame)."""

    LOOKAHEAD_SAMPLES = OLA_LAG_44K
    N_LF_BINS = 257
    N_BINS = N_BINS_44K   # 513
    N_ANCHORS = 65        # 65 * 8 = 520 (divisible by 8 for W8A8!)
    COND_CH = 8

    def __init__(self, in_dim: int = 256, c_mid: int = 16, c_exp: int = 24):
        super().__init__()
        self.in_dim = in_dim
        self.c_mid = c_mid
        self.c_exp = c_exp
        self.block_specs = ((3, 7, 1, 1), (3, 7, 1, 2), (3, 7, 2, 4))
        self.n_blocks = len(self.block_specs)

        self.in_norm = RMSNorm(in_dim, channel_first=True)
        self.up_proj = nn.Conv1d(in_dim, in_dim * 2, 1, bias=False)
        self.up_dw = CausalDepthwiseConv1d(in_dim, kernel_size=3, dilation=1)
        self.sub_norm = RMSNorm(in_dim, channel_first=True)

        self.gain_proj = nn.Conv1d(in_dim, 2 * self.N_BINS, 1, bias=True)
        self.cond_proj = nn.Conv1d(in_dim, self.N_ANCHORS * self.COND_CH, 1, bias=False)
        nn.init.constant_(self.gain_proj.bias, -4.0)

        # 8 cond + (ph_r, ph_i, ph_lm, pn_r, pn_i, pn_lm, base_gh, base_gn) = 16 channels!
        self.spec_in = nn.Conv2d(self.COND_CH + 8, c_mid, kernel_size=1, bias=True)
        self.freq_pos = nn.Parameter(torch.zeros((c_mid, self.N_BINS), dtype=torch.float32))
        self.static_rot_h = nn.Parameter(torch.zeros((2, self.N_LF_BINS), dtype=torch.float32))
        with torch.no_grad():
            self.static_rot_h[0].fill_(1.0)

        self.blocks = nn.ModuleList(
            [Causal2DConvNeXtBlock(c_mid, c_exp, kt=kt, kf=kf, dt=dt, df=df) for kt, kf, dt, df in self.block_specs]
        )
        self.out_norm = RMSNorm(c_mid, channel_first=True)
        # 4 outputs per bin: dlog_gh, dlog_gn, rot_h (Cayley a_h), rot_n (bounded Cayley a_n)
        self.phase_out = nn.Conv2d(c_mid, 4, kernel_size=1, bias=True)
        nn.init.zeros_(self.phase_out.weight)
        nn.init.zeros_(self.phase_out.bias)

        self.register_buffer("anchor_interp", _build_anchor_interp(self.N_BINS, self.N_ANCHORS), persistent=False)

    def learned_macs_per_frame(self) -> int:
        m = self.in_dim * (self.in_dim * 2)
        blk_mac = self.c_mid * 21 + 2 * self.c_mid * self.c_exp
        per_sub = (
            self.in_dim * 3
            + self.in_dim * (2 * self.N_BINS + self.N_ANCHORS * self.COND_CH)
            + self.N_BINS * ((self.COND_CH + 8) * self.c_mid + self.n_blocks * blk_mac + self.c_mid * 4)
        )
        return int(m + 2 * per_sub)

    @staticmethod
    def _cayley_unit(a: torch.Tensor) -> torch.Tensor:
        """Unit complex rotation R(a) = (1 - a^2 + 2ia) / (1 + a^2), identity at a=0."""
        a2 = a.square()
        inv = 1.0 / (1.0 + a2)
        return torch.complex((1.0 - a2) * inv, (2.0 * a) * inv)

    def _run_spectral(
        self,
        z: torch.Tensor,
        p_h_512: torch.Tensor,
        p_n_1024: torch.Tensor,
        up_state: torch.Tensor | None = None,
        block_states: list[torch.Tensor] | None = None,
    ):
        B, _, T = z.shape
        zn = self.in_norm(z)
        u = self.up_proj(zn).view(B, self.in_dim, 2, T).permute(0, 1, 3, 2).reshape(B, self.in_dim, 2 * T)
        u, next_up = self.up_dw(u, up_state)
        u = self.sub_norm(u)
        S = 2 * T

        gains_raw = self.gain_proj(u).float().clamp(-14.0, 4.0)
        base_log_gh = gains_raw[:, : self.N_BINS, :]
        base_log_gn = gains_raw[:, self.N_BINS :, :]

        anchors = self.cond_proj(u).view(B, self.COND_CH, self.N_ANCHORS, S)
        cond = torch.einsum("fa,bcas->bcfs", self.anchor_interp.to(anchors.dtype), anchors)  # [B, 8, 513, S]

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

        # Light [1,2,1]/4 frequency smoothing on noise log-gain (Astra) to suppress per-bin HF ringing
        log_gn_pad = F.pad(log_gn.transpose(1, 2), (1, 1), mode="replicate")
        log_gn = (0.25 * log_gn_pad[:, :, :-2] + 0.5 * log_gn_pad[:, :, 1:-1] + 0.25 * log_gn_pad[:, :, 2:]).transpose(1, 2)

        g_h_lf = torch.exp(log_gh_lf).clone()
        g_h_lf[:, -1, :] = 0.0
        g_n_full = torch.exp(log_gn)

        sr = self.static_rot_h.float()
        sr_norm = torch.sqrt(sr[0].square() + sr[1].square() + 1e-8)
        sr_c = torch.complex(sr[0] / sr_norm, sr[1] / sr_norm)[None, :, None]

        # Cayley phase rotations (a_n bounded to ±0.25 -> ±28 deg so noise carrier stays phase-coherent across OLA!)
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

    def _compose_eos(self, g_h_lf, g_n_full, rh_lf, rn_full, eos_h_512, eos_n_1024) -> torch.Tensor:
        y_lf = (2.0 * g_h_lf * rh_lf) * eos_h_512 + (g_n_full[:, : self.N_LF_BINS] * rn_full[:, : self.N_LF_BINS]) * eos_n_1024[:, : self.N_LF_BINS]
        y_hf = (g_n_full[:, self.N_LF_BINS :] * rn_full[:, self.N_LF_BINS :]) * eos_n_1024[:, self.N_LF_BINS :]
        return torch.cat([y_lf, y_hf], dim=1)

    def forward(
        self,
        z: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        src_state: SourceState44k | None = None,
    ) -> torch.Tensor:
        harm_22k, noise_44k, _ = synthesize_harmonic22k_and_noise44k(f0_hz, voiced, seeds, state=src_state)
        p_h = CausalHannSTFT512Hop128.analysis_full(harm_22k)
        p_n = CausalHannSTFT1024Hop256.analysis_full(noise_44k)
        y_spec, g_h, g_n, rh, rn, _, _ = self._run_spectral(z, p_h, p_n, None, None)

        B = harm_22k.shape[0]
        zeros_22k = torch.zeros((B, 384), dtype=harm_22k.dtype, device=harm_22k.device)
        zeros_44k = torch.zeros((B, 768), dtype=noise_44k.dtype, device=noise_44k.device)
        htail = F.pad(harm_22k, (384, 0))[:, -384:]
        ntail = F.pad(noise_44k, (768, 0))[:, -768:]
        eos_h, _ = CausalHannSTFT512Hop128.analysis_step(zeros_22k, htail)
        eos_n, _ = CausalHannSTFT1024Hop256.analysis_step(zeros_44k, ntail)
        eos_specs = self._compose_eos(g_h[:, :, -1:], g_n[:, :, -1:], rh[:, :, -1:], rn[:, :, -1:], eos_h, eos_n)
        pcm = CausalHannSTFT1024Hop256.synthesis_full(y_spec, eos_specs=eos_specs)
        return pcm.unsqueeze(1)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> Head44kState:
        return Head44kState(
            src=init_source_state_44k(batch_size, device),
            harm_tail_22k=torch.zeros((batch_size, 384), dtype=torch.float32, device=device),
            noise_tail_44k=torch.zeros((batch_size, 768), dtype=torch.float32, device=device),
            up_state=self.up_dw.init_state(batch_size, device, dtype),
            block_states=[b.init_state(batch_size, self.N_BINS, device, dtype) for b in self.blocks],
            ola_buf=torch.zeros((batch_size, 768), dtype=torch.float32, device=device),
            ola_primes=0,
            last_gh=None,
            last_gn=None,
            last_rh=None,
            last_rn=None,
        )

    def stream_step(
        self,
        z_chunk: torch.Tensor,
        f0_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        seeds: list[int],
        st: Head44kState,
    ) -> tuple[torch.Tensor, Head44kState]:
        harm_22k, noise_44k, next_src = synthesize_harmonic22k_and_noise44k(f0_chunk, v_chunk, seeds, state=st.src)
        p_h, next_ht = CausalHannSTFT512Hop128.analysis_step(harm_22k, st.harm_tail_22k)
        p_n, next_nt = CausalHannSTFT1024Hop256.analysis_step(noise_44k, st.noise_tail_44k)
        y_spec, g_h, g_n, rh, rn, next_up, next_bs = self._run_spectral(z_chunk, p_h, p_n, st.up_state, st.block_states)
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

    def stream_flush(self, st: Head44kState) -> torch.Tensor:
        if st.ola_primes == 0 or st.last_gh is None:
            return torch.empty((st.ola_buf.shape[0], 1, 0), dtype=torch.float32, device=st.ola_buf.device)
        zeros_22k = torch.zeros_like(st.harm_tail_22k)
        zeros_44k = torch.zeros_like(st.noise_tail_44k)
        eos_h, _ = CausalHannSTFT512Hop128.analysis_step(zeros_22k, st.harm_tail_22k)
        eos_n, _ = CausalHannSTFT1024Hop256.analysis_step(zeros_44k, st.noise_tail_44k)
        eos_specs = self._compose_eos(st.last_gh, st.last_gn, st.last_rh, st.last_rn, eos_h, eos_n)
        pcm = CausalHannSTFT1024Hop256.synthesis_flush(eos_specs, st.ola_buf, st.ola_primes)
        return pcm.unsqueeze(1)


def build_head_44k(head_name: str, in_dim: int = 256) -> nn.Module:
    if head_name == "h1024_knot289":
        return H1024Knot289Head(in_dim=in_dim, c_mid=24, c_exp=48)
    if head_name == "h1024_full513_slim":
        return H1024Full513SlimHead(in_dim=in_dim, c_mid=16, c_exp=24)
    raise ValueError(f"Unknown 44.1 kHz waveform head: {head_name!r}")
