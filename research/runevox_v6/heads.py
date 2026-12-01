"""Three competing strictly-causal pitch-conditioned waveform heads for RuneVox v6 Rung 1 bake-off:

1. `H512SubGainHead` (Flagship: Astra + Lead + Muse synthesis):
   - Trailing `512/256` sine-window causal STFT (`F=257`, exact `1`-frame = `11.61 ms` lookahead).
   - `256 -> 8` sub-frame (`64`-sample = `2.9 ms`) harmonic & noise attack gains applied BEFORE analysis FFT.
   - `256 -> 514` per-bin log-gains (periodic & aperiodic, floored -80 dB) + `256 -> 528` (33 anchors x 16 ch -> 257 bins).
   - 3x causal 2D ConvNeXt (`16/32`, `k=(kt=3, kf=5)`, SiLU, NO SnakeBeta) -> unit complex phase rotations -> `irfft(512)` + OLA.
   - ~273K params, ~1.33M learned MACs/frame.

2. `H256FourXHead` (High-Time-Res Contender: Claude Opus):
   - Causal `ConvTranspose1d(192, 192, k=8, s=4)` -> 4 subframes/mel (`hop=64`, `344.5 Hz`).
   - Trailing `256/64` periodic-Hann causal STFT (`F=129`, `192`-sample = `0.75`-frame lag).
   - Additive injection `proj([Re/Im P_h, Re/Im P_n]) (516 -> 192)` + 4x causal ConvNeXt (`192/384`, `k=7`, SiLU).
   - Predicts `m_h >= 0`, `m_n >= 0`, and complex residual `R` -> `Y = m_h*P_h + m_n*P_n + R` -> `irfft(256)` + OLA.
   - ~1.14M params, ~3.5M learned MACs/frame.

3. `SlimNsfMrfHead` (Time-Domain Fallback Control: Astra):
   - Causal `8x` (`256 -> 48`) + `8x` (`48 -> 24`) phase-upsampler stages with harmonic+noise injection at both rates.
   - 2-branch (`k=3, 7`, `d=1, 3`) causal `SnakeBeta` MRF at both rates + `16/4` Cartesian iSTFT (`12`-sample OLA lag).
   - ~166K params, ~1.31M learned MACs/frame.

Attribution / Modification Notice:
   `SlimNsfMrfHead` (`SnakeResBranch`, research-only fallback contender not used in shipped RuneVox v6)
   adapts the residual dilated multi-receptive-field convolution pattern from MB-iSTFT-VITS (Apache-2.0),
   HiFi-GAN (MIT), and VITS (MIT), modified by RuneVox for strictly-causal streaming with `SnakeBeta`
   activations and harmonic-prior conditioning. See repository-root `CREDITS` for full upstream notices.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from research.stage2_v3.model import CausalDepthwiseConv1d, RMSNorm
from research.vocos_v4.features import StreamingOLA, istft_same_ola
from research.vocos_v4.model import (
    ISTFT16_BIN_SCALES,
    SnakeBeta1d,
    StreamableConv1d,
    StreamableConvTranspose1d,
)

from .source import (
    CausalHannSTFT256Hop64,
    CausalHannSTFT512Hop128,
    CausalSineSTFT512,
    HOP_LENGTH,
    SourceState,
    init_source_state,
    synthesize_harmonic_and_noise,
)


def _apply_subframe_gains_64(sig: torch.Tensor, gains_4: torch.Tensor) -> torch.Tensor:
    """Multiply sample-rate signal `[B, T*256]` by 4x sub-frame (`64`-sample) gains `[B, 4, T]` cleanly."""
    B, T_samples = sig.shape
    T = gains_4.shape[-1]
    assert T_samples == T * 256
    # [B, 4, T] -> [B, T, 4] -> repeat 64 samples per sub-frame (strictly local inside frame t -> exact chunk parity!)
    g = gains_4.transpose(1, 2).unsqueeze(-1).expand(B, T, 4, 64).reshape(B, T * 256)
    return sig * g


class Causal2DConvNeXtBlock(nn.Module):
    """Causal-in-time (`kt=3`, left_pad=(kt-1)*dt), symmetric-in-freq (`kf`, pad=(kf//2)*df) 2D ConvNeXt."""

    def __init__(self, channels: int = 16, exp: int = 32, kt: int = 3, kf: int = 5, dt: int = 1, df: int = 1):
        super().__init__()
        self.channels = channels
        self.kt = kt
        self.kf = kf
        self.dt = dt
        self.df = df
        self.t_pad = (kt - 1) * dt
        self.f_pad = (kf // 2) * df
        self.norm = RMSNorm(channels, channel_first=True)
        self.dw = nn.Conv2d(channels, channels, kernel_size=(kf, kt), dilation=(df, dt), groups=channels)
        self.pw1 = nn.Conv2d(channels, exp, kernel_size=1, bias=False)
        self.pw2 = nn.Conv2d(exp, channels, kernel_size=1, bias=False)
        self.gamma = nn.Parameter(torch.full((channels,), 0.1, dtype=torch.float32))

    def init_state(self, batch_size: int, n_bins: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros((batch_size, self.channels, n_bins, self.t_pad), dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: [B, C, F, T]
        B, C, F_bins, T = x.shape
        h = self.norm(x.reshape(B, C, F_bins * T)).reshape(B, C, F_bins, T)
        if state is None:
            h_pad = F.pad(h, (self.t_pad, 0, self.f_pad, self.f_pad))
            next_state = None
        else:
            cat = torch.cat([state, h], dim=-1)
            next_state = cat[:, :, :, -self.t_pad :].detach().clone()
            h_pad = F.pad(cat, (0, 0, self.f_pad, self.f_pad))
        h = self.dw(h_pad)
        h = self.pw2(F.silu(self.pw1(h)))
        return x + h * self.gamma[None, :, None, None].to(h.dtype), next_state


class ComplexCausal2DConvNeXtBlock(nn.Module):
    """ComVo-inspired native complex-valued causal 2D ConvNeXt (`c_cplx = channels // 2` complex channels).

    Implements exact complex multiplication `(a + bi)(c + di) = (ac - bd) + (ad + bc)i` for both
    2D depthwise convolution and 1x1 pointwise mixing, with phase-preserving magnitude-gated activation
    `SiLU(|z|) * z / (|z| + eps)` so complex phase rotations stay equivariant by construction.
    """

    def __init__(self, channels: int = 24, exp: int = 48, kt: int = 3, kf: int = 7, dt: int = 1, df: int = 1):
        super().__init__()
        assert channels % 2 == 0 and exp % 2 == 0
        self.channels = channels
        self.c_cplx = channels // 2
        self.e_cplx = exp // 2
        self.kt = kt
        self.kf = kf
        self.dt = dt
        self.df = df
        self.t_pad = (kt - 1) * dt
        self.f_pad = (kf // 2) * df
        self.norm = RMSNorm(channels, channel_first=True)
        self.dw_re = nn.Conv2d(self.c_cplx, self.c_cplx, kernel_size=(kf, kt), dilation=(df, dt), groups=self.c_cplx, bias=False)
        self.dw_im = nn.Conv2d(self.c_cplx, self.c_cplx, kernel_size=(kf, kt), dilation=(df, dt), groups=self.c_cplx, bias=False)
        self.dw_bias_re = nn.Parameter(torch.zeros((self.c_cplx,), dtype=torch.float32))
        self.dw_bias_im = nn.Parameter(torch.zeros((self.c_cplx,), dtype=torch.float32))
        self.pw1_re = nn.Conv2d(self.c_cplx, self.e_cplx, kernel_size=1, bias=False)
        self.pw1_im = nn.Conv2d(self.c_cplx, self.e_cplx, kernel_size=1, bias=False)
        self.pw2_re = nn.Conv2d(self.e_cplx, self.c_cplx, kernel_size=1, bias=False)
        self.pw2_im = nn.Conv2d(self.e_cplx, self.c_cplx, kernel_size=1, bias=False)
        self.gamma = nn.Parameter(torch.full((channels,), 0.1, dtype=torch.float32))

    def init_state(self, batch_size: int, n_bins: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros((batch_size, self.channels, n_bins, self.t_pad), dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, C, F_bins, T = x.shape
        h = self.norm(x.reshape(B, C, F_bins * T)).reshape(B, C, F_bins, T)
        if state is None:
            h_pad = F.pad(h, (self.t_pad, 0, self.f_pad, self.f_pad))
            next_state = None
        else:
            cat = torch.cat([state, h], dim=-1)
            next_state = cat[:, :, :, -self.t_pad :].detach().clone()
            h_pad = F.pad(cat, (0, 0, self.f_pad, self.f_pad))
        xr, xi = h_pad[:, : self.c_cplx], h_pad[:, self.c_cplx :]
        dr = self.dw_re(xr) - self.dw_im(xi) + self.dw_bias_re[None, :, None, None].to(xr.dtype)
        di = self.dw_re(xi) + self.dw_im(xr) + self.dw_bias_im[None, :, None, None].to(xr.dtype)
        # Complex PW1
        p1r = self.pw1_re(dr) - self.pw1_im(di)
        p1i = self.pw1_re(di) + self.pw1_im(dr)
        # Phase-equivariant complex SiLU: sigmoid(|z|) * z
        mag = torch.sqrt(p1r.float().square() + p1i.float().square() + 1e-8)
        gate = torch.sigmoid(mag).to(p1r.dtype)
        p1r, p1i = p1r * gate, p1i * gate
        # Complex PW2
        yr = self.pw2_re(p1r) - self.pw2_im(p1i)
        yi = self.pw2_re(p1i) + self.pw2_im(p1r)
        out = torch.cat([yr, yi], dim=1)
        return x + out * self.gamma[None, :, None, None].to(out.dtype), next_state


@dataclass
class H512State:
    src: SourceState
    harm_tail: torch.Tensor      # [B, 256]
    noise_tail: torch.Tensor     # [B, 256]
    block_states: list[torch.Tensor]
    ola_tail: torch.Tensor       # [B, 256]
    ola_started: bool
    last_gh: torch.Tensor | None
    last_gn: torch.Tensor | None
    last_rh: torch.Tensor | None
    last_rn: torch.Tensor | None


class H512SubGainHead(nn.Module):
    """Flagship `512/256` harmonic+noise causal STFT head with 64-sample sub-frame attack gains."""

    LOOKAHEAD_SAMPLES = 256
    N_BINS = 257
    N_ANCHORS = 33
    COND_CH = 16

    def __init__(self, in_dim: int = 256, n_blocks: int = 3, c_mid: int = 16, c_exp: int = 32):
        super().__init__()
        self.in_dim = in_dim
        self.n_blocks = n_blocks
        self.c_mid = c_mid
        self.c_exp = c_exp
        self.in_norm = RMSNorm(in_dim, channel_first=True)
        self.gain_proj = nn.Conv1d(in_dim, 2 * self.N_BINS, 1, bias=True)
        self.cond_proj = nn.Conv1d(in_dim, self.N_ANCHORS * self.COND_CH, 1, bias=False)
        self.subgain_proj = nn.Conv1d(in_dim, 8, 1, bias=True)
        # Initialize log-gains conservatively around -4.0 (quiet start, prevents early divergence)
        nn.init.constant_(self.gain_proj.bias, -4.0)
        nn.init.constant_(self.subgain_proj.bias, 0.0)

        self.spec_in = nn.Conv2d(self.COND_CH + 4, c_mid, kernel_size=1, bias=True)
        self.blocks = nn.ModuleList([Causal2DConvNeXtBlock(c_mid, c_exp, kt=3, kf=5) for _ in range(n_blocks)])
        self.out_norm = RMSNorm(c_mid, channel_first=True)
        # Predict (cos_h, sin_h, cos_n, sin_n) complex phase rotations (unit normalized!)
        self.phase_out = nn.Conv2d(c_mid, 4, kernel_size=1, bias=True)
        # Init phase rotation to identity (1, 0, 1, 0)
        nn.init.zeros_(self.phase_out.weight)
        with torch.no_grad():
            self.phase_out.bias.copy_(torch.tensor([1.0, 0.0, 1.0, 0.0]))
        # Precomputed exact piecewise-linear interpolation matrix [257, 33] (deterministic on CUDA backward!)
        mat = torch.zeros((self.N_BINS, self.N_ANCHORS), dtype=torch.float32)
        for f in range(self.N_BINS):
            pos = f * (self.N_ANCHORS - 1) / float(self.N_BINS - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, self.N_ANCHORS - 1)
            frac = pos - lo
            mat[f, lo] += 1.0 - frac
            mat[f, hi] += frac
        self.register_buffer("anchor_interp", mat, persistent=False)

    def learned_macs_per_frame(self) -> int:
        m = self.in_dim * (2 * self.N_BINS + self.N_ANCHORS * self.COND_CH + 8)
        m += self.N_BINS * ((self.COND_CH + 4) * self.c_mid + self.n_blocks * (self.c_mid * 15 + 2 * self.c_mid * self.c_exp) + self.c_mid * 4)
        return int(m)

    def _run_spectral(
        self,
        z: torch.Tensor,       # [B, 256, T]
        p_h: torch.Tensor,     # [B, 257, T] complex64
        p_n: torch.Tensor,     # [B, 257, T] complex64
        block_states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        B, _, T = z.shape
        zn = self.in_norm(z)
        # Log-gains clamped to [-12.0, +4.0] (~-104 dB to +35 dB) so silent frames drop cleanly below -80 dB
        gains_raw = self.gain_proj(zn).float().clamp(-12.0, 4.0)
        g_h = torch.exp(gains_raw[:, : self.N_BINS, :])     # [B, 257, T]
        g_n = torch.exp(gains_raw[:, self.N_BINS :, :])     # [B, 257, T]

        # 33 frequency anchors -> 257 FFT bins via deterministic precomputed linear interpolation matrix
        anchors = self.cond_proj(zn).view(B, self.COND_CH, self.N_ANCHORS, T)  # [B, 16, 33, T]
        cond = torch.einsum("fa,bcat->bcft", self.anchor_interp.to(anchors.dtype), anchors)  # [B, 16, 257, T]

        # Normalize source complex features softly so the 2D refiner sees well-scaled inputs across F0/RMS
        src_scale = 1.0 / math.sqrt(512.0)
        src_feats = torch.stack(
            [p_h.real * src_scale, p_h.imag * src_scale, p_n.real * src_scale, p_n.imag * src_scale],
            dim=1,
        ).to(cond.dtype)  # [B, 4, 257, T]

        h = self.spec_in(torch.cat([cond, src_feats], dim=1))
        next_states = [] if block_states is not None else None
        for i, blk in enumerate(self.blocks):
            st_i = None if block_states is None else block_states[i]
            h, nst = blk(h, st_i)
            if next_states is not None:
                next_states.append(nst)
        h = self.out_norm(h.reshape(B, self.c_mid, self.N_BINS * T)).reshape(B, self.c_mid, self.N_BINS, T)
        rot_raw = self.phase_out(h).float()  # [B, 4, 257, T]

        # Unit complex phase rotations (strictly bounded magnitude 1 -> cannot create spurious resonance tones!)
        rh_re, rh_im = rot_raw[:, 0], rot_raw[:, 1]
        rn_re, rn_im = rot_raw[:, 2], rot_raw[:, 3]
        rh_norm = torch.sqrt(rh_re.square() + rh_im.square() + 1e-8)
        rn_norm = torch.sqrt(rn_re.square() + rn_im.square() + 1e-8)
        rh = torch.complex(rh_re / rh_norm, rh_im / rh_norm)
        rn = torch.complex(rn_re / rn_norm, rn_im / rn_norm)

        # Keep DC (bin 0) and Nyquist (bin 256) strictly real
        rh = rh.clone()
        rn = rn.clone()
        rh[:, 0, :] = torch.complex(rh[:, 0, :].real.sign(), torch.zeros_like(rh[:, 0, :].imag))
        rh[:, -1, :] = torch.complex(rh[:, -1, :].real.sign(), torch.zeros_like(rh[:, -1, :].imag))
        rn[:, 0, :] = torch.complex(rn[:, 0, :].real.sign(), torch.zeros_like(rn[:, 0, :].imag))
        rn[:, -1, :] = torch.complex(rn[:, -1, :].real.sign(), torch.zeros_like(rn[:, -1, :].imag))

        y_spec = (g_h * rh) * p_h + (g_n * rn) * p_n
        return y_spec, g_h, g_n, rh, rn, next_states

    def _subgains(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Bounded positive 64-sample sub-frame attack gains in (0, 2) via 2 * sigmoid
        sg = 2.0 * torch.sigmoid(self.subgain_proj(self.in_norm(z)).float())  # [B, 8, T]
        return sg[:, :4, :], sg[:, 4:, :]

    def forward(
        self,
        z: torch.Tensor,          # [B, 256, T]
        f0_hz: torch.Tensor,      # [B, T]
        voiced: torch.Tensor,     # [B, T]
        seeds: list[int],
        src_state: SourceState | None = None,
    ) -> torch.Tensor:
        """Full-utterance/crop forward pass -> `[B, 1, T*256]`."""
        harm, noise, _ = synthesize_harmonic_and_noise(f0_hz, voiced, seeds, state=src_state)
        sg_h, sg_n = self._subgains(z)
        harm_g = _apply_subframe_gains_64(harm, sg_h)
        noise_g = _apply_subframe_gains_64(noise, sg_n)

        p_h = CausalSineSTFT512.analysis_full(harm_g)
        p_n = CausalSineSTFT512.analysis_full(noise_g)
        y_spec, g_h, g_n, rh, rn, _ = self._run_spectral(z, p_h, p_n, None)

        # Exact EOS frame matching streaming flush: analyze 256-sample zero source tail after last frame
        eos_h, _ = CausalSineSTFT512.analysis_step(torch.zeros_like(harm_g[:, -256:]), harm_g[:, -256:])
        eos_n, _ = CausalSineSTFT512.analysis_step(torch.zeros_like(noise_g[:, -256:]), noise_g[:, -256:])
        eos_spec = (g_h[:, :, -1:] * rh[:, :, -1:]) * eos_h + (g_n[:, :, -1:] * rn[:, :, -1:]) * eos_n
        pcm = CausalSineSTFT512.synthesis_full(y_spec, eos_spec=eos_spec)
        return pcm.unsqueeze(1)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> H512State:
        return H512State(
            src=init_source_state(batch_size, device),
            harm_tail=torch.zeros((batch_size, 256), dtype=torch.float32, device=device),
            noise_tail=torch.zeros((batch_size, 256), dtype=torch.float32, device=device),
            block_states=[b.init_state(batch_size, self.N_BINS, device, dtype) for b in self.blocks],
            ola_tail=torch.zeros((batch_size, 256), dtype=torch.float32, device=device),
            ola_started=False,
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
        st: H512State,
    ) -> tuple[torch.Tensor, H512State]:
        harm, noise, next_src = synthesize_harmonic_and_noise(f0_chunk, v_chunk, seeds, state=st.src)
        sg_h, sg_n = self._subgains(z_chunk)
        harm_g = _apply_subframe_gains_64(harm, sg_h)
        noise_g = _apply_subframe_gains_64(noise, sg_n)

        p_h, next_ht = CausalSineSTFT512.analysis_step(harm_g, st.harm_tail)
        p_n, next_nt = CausalSineSTFT512.analysis_step(noise_g, st.noise_tail)
        y_spec, g_h, g_n, rh, rn, next_bs = self._run_spectral(z_chunk, p_h, p_n, st.block_states)
        pcm, next_ola, next_started = CausalSineSTFT512.synthesis_step(y_spec, st.ola_tail, st.ola_started)
        return pcm.unsqueeze(1), H512State(
            src=next_src,
            harm_tail=next_ht,
            noise_tail=next_nt,
            block_states=next_bs,
            ola_tail=next_ola,
            ola_started=next_started,
            last_gh=g_h[:, :, -1:].detach().clone(),
            last_gn=g_n[:, :, -1:].detach().clone(),
            last_rh=rh[:, :, -1:].detach().clone(),
            last_rn=rn[:, :, -1:].detach().clone(),
        )

    def stream_flush(self, st: H512State) -> torch.Tensor:
        if not st.ola_started or st.last_gh is None:
            return torch.empty((st.ola_tail.shape[0], 1, 0), dtype=torch.float32, device=st.ola_tail.device)
        zeros = torch.zeros_like(st.harm_tail)
        eos_h, _ = CausalSineSTFT512.analysis_step(zeros, st.harm_tail)
        eos_n, _ = CausalSineSTFT512.analysis_step(zeros, st.noise_tail)
        eos_spec = (st.last_gh * st.last_rh) * eos_h + (st.last_gn * st.last_rn) * eos_n
        pcm = CausalSineSTFT512.synthesis_flush(eos_spec, st.ola_tail, st.ola_started)
        return pcm.unsqueeze(1)


class CausalConvNeXt1dBlock(nn.Module):
    """Causal 1D ConvNeXt block (`dwconv k=7`, RMSNorm, SiLU, NO SnakeBeta)."""

    def __init__(self, dim: int = 192, exp: int = 384, kernel_size: int = 7):
        super().__init__()
        self.dim = dim
        self.exp = exp
        self.kernel_size = kernel_size
        self.norm = RMSNorm(dim, channel_first=True)
        self.dw = CausalDepthwiseConv1d(dim, kernel_size=kernel_size, dilation=1)
        self.pw1 = nn.Conv1d(dim, exp, 1, bias=False)
        self.pw2 = nn.Conv1d(exp, dim, 1, bias=False)
        self.gamma = nn.Parameter(torch.full((dim,), 0.1, dtype=torch.float32))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.dw.init_state(batch_size, device, dtype)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm(x)
        h, nst = self.dw(h, state)
        h = self.pw2(F.silu(self.pw1(h)))
        return x + h * self.gamma[None, :, None].to(h.dtype), nst


@dataclass
class H256State:
    src: SourceState
    harm_tail: torch.Tensor   # [B, 192]
    noise_tail: torch.Tensor  # [B, 192]
    up_state: object
    block_states: list[torch.Tensor]
    ola_buf: torch.Tensor     # [B, 192]
    ola_primes: int
    last_mh: torch.Tensor | None
    last_mn: torch.Tensor | None


class H256FourXHead(nn.Module):
    """Claude Opus's `H4` high-time-res contender: 4x subframe (`hop=64`), `n_fft=256` Hann STFT (`F=129`)."""

    LOOKAHEAD_SAMPLES = 192
    N_BINS = 129

    def __init__(self, in_dim: int = 256, dim: int = 192, exp: int = 384, n_blocks: int = 4):
        super().__init__()
        self.in_dim = in_dim
        self.dim = dim
        self.exp = exp
        self.n_blocks = n_blocks
        self.in_norm = RMSNorm(in_dim, channel_first=True)
        self.to_up = nn.Conv1d(in_dim, dim, 1, bias=False)
        # Strictly causal 4x upsampler: use repeat_interleave(4) + causal k=5 dwconv + pw instead of
        # centered ConvTranspose1d so there is zero transposed-conv right-pad delay!
        self.up_dw = CausalDepthwiseConv1d(dim, kernel_size=5, dilation=1)
        self.up_pw = nn.Conv1d(dim, dim, 1, bias=False)
        self.src_proj = nn.Conv1d(4 * self.N_BINS, dim, 1, bias=True)
        self.blocks = nn.ModuleList([CausalConvNeXt1dBlock(dim, exp, kernel_size=7) for _ in range(n_blocks)])
        self.out_norm = RMSNorm(dim, channel_first=True)
        # Predict log(m_h) [129], log(m_n) [129], complex residual R (re [129], im [129])
        self.out_proj = nn.Conv1d(dim, 4 * self.N_BINS, 1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        with torch.no_grad():
            self.out_proj.bias[: 2 * self.N_BINS].fill_(-4.0)
            self.out_proj.bias[2 * self.N_BINS :].fill_(0.0)

    def learned_macs_per_frame(self) -> int:
        # 1 frame = 4 subframes at hop=64
        m = self.in_dim * self.dim
        m += 4 * (
            self.dim * 5
            + self.dim * self.dim
            + (4 * self.N_BINS) * self.dim
            + self.n_blocks * (self.dim * 7 + 2 * self.dim * self.exp)
            + self.dim * (4 * self.N_BINS)
        )
        return int(m)

    def _run_subframes(
        self,
        z: torch.Tensor,     # [B, 256, T]
        p_h: torch.Tensor,   # [B, 129, 4*T] complex64
        p_n: torch.Tensor,   # [B, 129, 4*T] complex64
        up_state: torch.Tensor | None = None,
        block_states: list[torch.Tensor] | None = None,
    ):
        h = self.to_up(self.in_norm(z))  # [B, 192, T]
        h4 = h.repeat_interleave(4, dim=-1)  # [B, 192, 4*T]
        h4, next_up = self.up_dw(h4, up_state)
        h4 = self.up_pw(F.silu(h4))

        src_scale = 1.0 / math.sqrt(256.0)
        src_feat = torch.cat(
            [p_h.real * src_scale, p_h.imag * src_scale, p_n.real * src_scale, p_n.imag * src_scale],
            dim=1,
        ).to(h4.dtype)
        h4 = h4 + self.src_proj(src_feat)

        next_bs = [] if block_states is not None else None
        for i, blk in enumerate(self.blocks):
            st_i = None if block_states is None else block_states[i]
            h4, nst = blk(h4, st_i)
            if next_bs is not None:
                next_bs.append(nst)

        raw = self.out_proj(self.out_norm(h4)).float()  # [B, 516, 4*T]
        m_h = torch.exp(raw[:, : self.N_BINS, :].clamp(-12.0, 4.0))
        m_n = torch.exp(raw[:, self.N_BINS : 2 * self.N_BINS, :].clamp(-12.0, 4.0))
        r_re = raw[:, 2 * self.N_BINS : 3 * self.N_BINS, :]
        r_im = raw[:, 3 * self.N_BINS :, :].clone()
        r_im[:, 0, :] = 0.0
        r_im[:, -1, :] = 0.0
        r_c = torch.complex(r_re, r_im) * 0.5
        y_spec = m_h * p_h + m_n * p_n + r_c
        return y_spec, m_h, m_n, next_up, next_bs

    def forward(
        self,
        z: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        src_state: SourceState | None = None,
    ) -> torch.Tensor:
        harm, noise, _ = synthesize_harmonic_and_noise(f0_hz, voiced, seeds, state=src_state)
        p_h = CausalHannSTFT256Hop64.analysis_full(harm)
        p_n = CausalHannSTFT256Hop64.analysis_full(noise)
        y_spec, m_h, m_n, _, _ = self._run_subframes(z, p_h, p_n, None, None)

        zeros = torch.zeros_like(harm[:, -192:])
        eos_h, _ = CausalHannSTFT256Hop64.analysis_step(zeros, harm[:, -192:])
        eos_n, _ = CausalHannSTFT256Hop64.analysis_step(zeros, noise[:, -192:])
        eos_specs = m_h[:, :, -1:] * eos_h + m_n[:, :, -1:] * eos_n
        pcm = CausalHannSTFT256Hop64.synthesis_full(y_spec, eos_specs=eos_specs)
        return pcm.unsqueeze(1)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> H256State:
        return H256State(
            src=init_source_state(batch_size, device),
            harm_tail=torch.zeros((batch_size, 192), dtype=torch.float32, device=device),
            noise_tail=torch.zeros((batch_size, 192), dtype=torch.float32, device=device),
            up_state=self.up_dw.init_state(batch_size, device, dtype),
            block_states=[b.init_state(batch_size, device, dtype) for b in self.blocks],
            ola_buf=torch.zeros((batch_size, 192), dtype=torch.float32, device=device),
            ola_primes=0,
            last_mh=None,
            last_mn=None,
        )

    def stream_step(
        self,
        z_chunk: torch.Tensor,
        f0_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        seeds: list[int],
        st: H256State,
    ) -> tuple[torch.Tensor, H256State]:
        harm, noise, next_src = synthesize_harmonic_and_noise(f0_chunk, v_chunk, seeds, state=st.src)
        p_h, next_ht = CausalHannSTFT256Hop64.analysis_step(harm, st.harm_tail)
        p_n, next_nt = CausalHannSTFT256Hop64.analysis_step(noise, st.noise_tail)
        y_spec, m_h, m_n, next_up, next_bs = self._run_subframes(z_chunk, p_h, p_n, st.up_state, st.block_states)
        pcm, next_ola, next_primes = CausalHannSTFT256Hop64.synthesis_step(y_spec, st.ola_buf, st.ola_primes)
        return pcm.unsqueeze(1), H256State(
            src=next_src,
            harm_tail=next_ht,
            noise_tail=next_nt,
            up_state=next_up,
            block_states=next_bs,
            ola_buf=next_ola,
            ola_primes=next_primes,
            last_mh=m_h[:, :, -1:].detach().clone(),
            last_mn=m_n[:, :, -1:].detach().clone(),
        )

    def stream_flush(self, st: H256State) -> torch.Tensor:
        if st.ola_primes == 0 or st.last_mh is None:
            return torch.empty((st.ola_buf.shape[0], 1, 0), dtype=torch.float32, device=st.ola_buf.device)
        zeros = torch.zeros_like(st.harm_tail)
        eos_h, _ = CausalHannSTFT256Hop64.analysis_step(zeros, st.harm_tail)
        eos_n, _ = CausalHannSTFT256Hop64.analysis_step(zeros, st.noise_tail)
        eos_specs = st.last_mh * eos_h + st.last_mn * eos_n
        pcm = CausalHannSTFT256Hop64.synthesis_flush(eos_specs, st.ola_buf, st.ola_primes)
        return pcm.unsqueeze(1)


class CausalSnakeResBranch(nn.Module):
    """Strictly causal 2-layer SnakeBeta MRF branch (dilations 1, 3; zero right-pad lookahead!)."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilations = (1, 3)
        self.c1 = nn.ModuleList(
            [StreamableConv1d(channels, channels, kernel_size, dilation=d, left_pad=d * (kernel_size - 1), right_pad=0) for d in self.dilations]
        )
        self.c2 = nn.ModuleList(
            [StreamableConv1d(channels, channels, kernel_size, dilation=1, left_pad=kernel_size - 1, right_pad=0) for _ in self.dilations]
        )
        self.a1 = nn.ModuleList([SnakeBeta1d(channels) for _ in self.dilations])
        self.a2 = nn.ModuleList([SnakeBeta1d(channels) for _ in self.dilations])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2, a1, a2 in zip(self.c1, self.c2, self.a1, self.a2, strict=True):
            x = x + c2(a2(c1(a1(x))))
        return x

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict:
        return dict(
            c1=[torch.zeros((batch_size, self.channels, c.left_pad), dtype=dtype, device=device) for c in self.c1],
            c2=[torch.zeros((batch_size, self.channels, c.left_pad), dtype=dtype, device=device) for c in self.c2],
        )

    def stream_step(self, x: torch.Tensor, st: dict) -> tuple[torch.Tensor, dict]:
        h = x
        nc1, nc2 = [], []
        for i, (c1, c2, a1, a2) in enumerate(zip(self.c1, self.c2, self.a1, self.a2, strict=True)):
            xt, s1 = c1.stream_step(a1(h), st["c1"][i])
            xt, s2 = c2.stream_step(a2(xt), st["c2"][i])
            h = h + xt
            nc1.append(s1)
            nc2.append(s2)
        return h, dict(c1=nc1, c2=nc2)


class CausalSnakeMRF(nn.Module):
    """2-branch strictly-causal MRF (`k = 3, 7`, `d = 1, 3`)."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.branches = nn.ModuleList([CausalSnakeResBranch(channels, k) for k in (3, 7)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.branches[0](x) + self.branches[1](x))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> list[dict]:
        return [b.init_state(batch_size, device, dtype) for b in self.branches]

    def stream_step(self, x: torch.Tensor, st: list[dict]) -> tuple[torch.Tensor, list[dict]]:
        y0, s0 = self.branches[0].stream_step(x, st[0])
        y1, s1 = self.branches[1].stream_step(x, st[1])
        return 0.5 * (y0 + y1), [s0, s1]


@dataclass
class SlimNsfState:
    src: SourceState
    mrf0: list[dict]
    mrf1: list[dict]
    post_buf: torch.Tensor
    ola_tail: torch.Tensor   # [B, 12]
    ola_win_tail: torch.Tensor
    started: bool


class SlimNsfMrfHead(nn.Module):
    """Astra's time-domain fallback control: causal 8x/8x channel-to-time upsamplers + source injection + 2-branch Snake MRF + 16/4 iSTFT."""

    LOOKAHEAD_SAMPLES = 12

    def __init__(self, in_dim: int = 256, c0: int = 48, c1: int = 24):
        super().__init__()
        self.in_dim = in_dim
        self.c0 = c0
        self.c1 = c1
        self.in_norm = RMSNorm(in_dim, channel_first=True)
        # Strictly causal 8x channel-to-time (pixelshuffle1d) upsampler — 0 right-pad lookahead!
        self.up0 = nn.Conv1d(in_dim, c0 * 8, 1, bias=True)
        self.src0 = nn.Conv1d(2, c0, kernel_size=32, stride=32, padding=0, bias=False)
        self.mrf0 = CausalSnakeMRF(c0)

        self.act1 = SnakeBeta1d(c0)
        self.up1 = nn.Conv1d(c0, c1 * 8, 1, bias=True)
        self.src1 = nn.Conv1d(2, c1, kernel_size=4, stride=4, padding=0, bias=False)
        self.mrf1 = CausalSnakeMRF(c1)

        self.act2 = SnakeBeta1d(c1)
        self.conv_post = StreamableConv1d(c1, 16, kernel_size=3, dilation=1, left_pad=2, right_pad=0, use_weight_norm=True)
        scales = torch.tensor(ISTFT16_BIN_SCALES, dtype=torch.float32)
        self.register_buffer("bin_scales", scales, persistent=False)
        idx = torch.arange(16, dtype=torch.float64)
        win = (0.5 - 0.5 * torch.cos(2.0 * math.pi * idx / 16.0)).float()
        self.register_buffer("istft_win", win, persistent=False)

    def learned_macs_per_frame(self) -> int:
        # up0 (1x) + src0 (8x) + mrf0 (8x, 2 branches, k=3+7=10, 2 convs x 2 dil)
        # + up1 (8x) + src1 (64x) + mrf1 (64x) + conv_post (64x)
        m = self.in_dim * (self.c0 * 8)
        m += 8 * (2 * 32 * self.c0 + 4 * 10 * self.c0 * self.c0 + self.c0 * (self.c1 * 8))
        m += 64 * (2 * 4 * self.c1 + 4 * 10 * self.c1 * self.c1 + 3 * self.c1 * 16)
        return int(m)

    def _istft16_full(self, head_out: torch.Tensor) -> torch.Tensor:
        # head_out: [B, 16, S] -> complex [B, 9, S] -> irfft(16) -> trailing-hop 16/4 OLA (exact 12-sample lag)
        B, _, S = head_out.shape
        x = head_out.float()
        sc = self.bin_scales[None, :, None]
        re = torch.zeros((B, 9, S), dtype=torch.float32, device=x.device)
        im = torch.zeros((B, 9, S), dtype=torch.float32, device=x.device)
        re[:, 0, :] = x[:, 0, :] * sc[:, 0, :]
        re[:, 1:8, :] = x[:, 1:8, :] * sc[:, 1:8, :]
        im[:, 1:8, :] = x[:, 8:15, :] * sc[:, 1:8, :]
        re[:, 8, :] = x[:, 15, :] * sc[:, 8, :]
        spec = torch.complex(re, im)
        # Trailing OLA matching StreamingOLA (prepend 0, flush 3 zero frames -> exact S*4 samples, 12-sample delay!)
        eos = torch.zeros((B, 9, 3), dtype=spec.dtype, device=spec.device)
        all_spec = torch.cat([spec, eos], dim=-1)  # [B, 9, S+3]
        win = self.istft_win
        # sum(w^2) over 4-frame overlap for 16-pt periodic Hann is 1.5
        td = torch.fft.irfft(all_spec.transpose(1, 2), n=16, dim=-1) * (win / 1.5)[None, None, :]
        out = (
            td[:, 0:S, 12:16]
            + td[:, 1 : S + 1, 8:12]
            + td[:, 2 : S + 2, 4:8]
            + td[:, 3 : S + 3, 0:4]
        )
        return out.reshape(B, 1, S * 4)

    def forward(
        self,
        z: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        src_state: SourceState | None = None,
    ) -> torch.Tensor:
        B, _, T = z.shape
        harm, noise, _ = synthesize_harmonic_and_noise(f0_hz, voiced, seeds, state=src_state)
        src2 = torch.stack([harm, noise], dim=1).to(z.dtype)  # [B, 2, T*256]

        # 8x rate
        h0 = self.up0(self.in_norm(z)).view(B, self.c0, 8, T).permute(0, 1, 3, 2).reshape(B, self.c0, 8 * T)
        h0 = h0 + self.src0(src2)
        h0 = self.mrf0(h0)

        # 64x rate
        h1 = self.up1(self.act1(h0)).view(B, self.c1, 8, 8 * T).permute(0, 1, 3, 2).reshape(B, self.c1, 64 * T)
        h1 = h1 + self.src1(src2)
        h1 = self.mrf1(h1)

        head_out = self.conv_post(self.act2(h1))
        return self._istft16_full(head_out)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> SlimNsfState:
        return SlimNsfState(
            src=init_source_state(batch_size, device),
            mrf0=self.mrf0.init_state(batch_size, device, dtype),
            mrf1=self.mrf1.init_state(batch_size, device, dtype),
            post_buf=torch.zeros((batch_size, self.c1, self.conv_post.left_pad), dtype=dtype, device=device),
            ola_tail=torch.zeros((batch_size, 12), dtype=torch.float32, device=device),
            ola_win_tail=torch.zeros((batch_size,), dtype=torch.int64, device=device),  # tracks prime count 0..3
            started=False,
        )

    def stream_step(
        self,
        z_chunk: torch.Tensor,
        f0_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        seeds: list[int],
        st: SlimNsfState,
    ) -> tuple[torch.Tensor, SlimNsfState]:
        B, _, C = z_chunk.shape
        harm, noise, next_src = synthesize_harmonic_and_noise(f0_chunk, v_chunk, seeds, state=st.src)
        src2 = torch.stack([harm, noise], dim=1).to(z_chunk.dtype)

        h0 = self.up0(self.in_norm(z_chunk)).view(B, self.c0, 8, C).permute(0, 1, 3, 2).reshape(B, self.c0, 8 * C)
        h0 = h0 + self.src0(src2)
        h0, next_m0 = self.mrf0.stream_step(h0, st.mrf0)

        h1 = self.up1(self.act1(h0)).view(B, self.c1, 8, 8 * C).permute(0, 1, 3, 2).reshape(B, self.c1, 64 * C)
        h1 = h1 + self.src1(src2)
        h1, next_m1 = self.mrf1.stream_step(h1, st.mrf1)

        head_out, next_pb = self.conv_post.stream_step(self.act2(h1), st.post_buf)

        # Streaming 16/4 trailing OLA
        S = head_out.shape[-1]
        x = head_out.float()
        sc = self.bin_scales[None, :, None]
        re = torch.zeros((B, 9, S), dtype=torch.float32, device=x.device)
        im = torch.zeros((B, 9, S), dtype=torch.float32, device=x.device)
        re[:, 0, :] = x[:, 0, :] * sc[:, 0, :]
        re[:, 1:8, :] = x[:, 1:8, :] * sc[:, 1:8, :]
        im[:, 1:8, :] = x[:, 8:15, :] * sc[:, 1:8, :]
        re[:, 8, :] = x[:, 15, :] * sc[:, 8, :]
        td = torch.fft.irfft(torch.complex(re, im).transpose(1, 2), n=16, dim=-1) * (self.istft_win / 1.5)[None, None, :]

        buf = st.ola_tail.clone()
        primes = int(st.ola_win_tail[0].item())
        outs = []
        for i in range(S):
            cur = torch.cat([buf + td[:, i, :12], td[:, i, 12:16]], dim=-1)
            if primes >= 3:
                outs.append(cur[:, :4])
            else:
                primes += 1
            buf = cur[:, 4:]
        pcm = torch.cat(outs, dim=-1) if outs else torch.empty((B, 0), dtype=torch.float32, device=x.device)
        return pcm.unsqueeze(1), SlimNsfState(
            src=next_src,
            mrf0=next_m0,
            mrf1=next_m1,
            post_buf=next_pb,
            ola_tail=buf.detach().clone(),
            ola_win_tail=torch.full_like(st.ola_win_tail, primes),
            started=True,
        )

    def stream_flush(self, st: SlimNsfState) -> torch.Tensor:
        if not st.started:
            return torch.empty((st.ola_tail.shape[0], 1, 0), dtype=torch.float32, device=st.ola_tail.device)
        buf = st.ola_tail.clone()
        primes = int(st.ola_win_tail[0].item())
        outs = []
        for _ in range(3):
            cur = torch.cat([buf, torch.zeros((buf.shape[0], 4), dtype=torch.float32, device=buf.device)], dim=-1)
            if primes >= 3:
                outs.append(cur[:, :4])
            else:
                primes += 1
            buf = cur[:, 4:]
        pcm = torch.cat(outs, dim=-1) if outs else torch.empty((buf.shape[0], 0), dtype=torch.float32, device=buf.device)
        return pcm.unsqueeze(1)


class H512V2Head(H512SubGainHead):
    """Upgraded Rung 1.5 `512/256` head: dilated-freq 2D-STFT refiner (`RF=49` bins / 2.1 kHz),
    log-magnitude input features, per-bin log-gain refinement + unit complex phase rotation,
    and optional ComVo-style native complex 2D ConvNeXt (`complex_2d=True`).
    """

    def __init__(self, in_dim: int = 256, c_mid: int = 24, c_exp: int = 48, complex_2d: bool = False):
        nn.Module.__init__(self)
        self.in_dim = in_dim
        self.c_mid = c_mid
        self.c_exp = c_exp
        self.complex_2d = complex_2d
        self.block_specs = ((3, 7, 1, 1), (3, 7, 1, 2), (3, 7, 2, 4), (3, 7, 1, 1))
        self.n_blocks = len(self.block_specs)

        self.in_norm = RMSNorm(in_dim, channel_first=True)
        self.gain_proj = nn.Conv1d(in_dim, 2 * self.N_BINS, 1, bias=True)
        self.cond_proj = nn.Conv1d(in_dim, self.N_ANCHORS * self.COND_CH, 1, bias=False)
        self.subgain_proj = nn.Conv1d(in_dim, 8, 1, bias=True)
        nn.init.constant_(self.gain_proj.bias, -4.0)
        nn.init.constant_(self.subgain_proj.bias, 0.0)

        # Input: 16 cond + [Re/Im/log|P_h|, Re/Im/log|P_n|] (6 ch) = 22 ch
        self.spec_in = nn.Conv2d(self.COND_CH + 6, c_mid, kernel_size=1, bias=True)
        blk_cls = ComplexCausal2DConvNeXtBlock if complex_2d else Causal2DConvNeXtBlock
        self.blocks = nn.ModuleList(
            [blk_cls(c_mid, c_exp, kt=kt, kf=kf, dt=dt, df=df) for kt, kf, dt, df in self.block_specs]
        )
        self.out_norm = RMSNorm(c_mid, channel_first=True)
        # Predict 6 outputs per bin: (cos_h, sin_h, cos_n, sin_n, dlog_gh, dlog_gn)
        self.phase_out = nn.Conv2d(c_mid, 6, kernel_size=1, bias=True)
        nn.init.zeros_(self.phase_out.weight)
        with torch.no_grad():
            self.phase_out.bias.copy_(torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0]))

        mat = torch.zeros((self.N_BINS, self.N_ANCHORS), dtype=torch.float32)
        for f in range(self.N_BINS):
            pos = f * (self.N_ANCHORS - 1) / float(self.N_BINS - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, self.N_ANCHORS - 1)
            frac = pos - lo
            mat[f, lo] += 1.0 - frac
            mat[f, hi] += frac
        self.register_buffer("anchor_interp", mat, persistent=False)

    def learned_macs_per_frame(self) -> int:
        m = self.in_dim * (2 * self.N_BINS + self.N_ANCHORS * self.COND_CH + 8)
        if self.complex_2d:
            # Complex dw: 4 real convs on c/2 -> 4 * (c/2) * 21 = 42*c; complex pw1+pw2: 2 * 4*(c/2)*(e/2) = 2*c*e
            blk_mac = 2 * self.c_mid * 21 + 2 * self.c_mid * self.c_exp
        else:
            blk_mac = self.c_mid * 21 + 2 * self.c_mid * self.c_exp
        m += self.N_BINS * ((self.COND_CH + 6) * self.c_mid + self.n_blocks * blk_mac + self.c_mid * 6)
        return int(m)

    def _run_spectral(
        self,
        z: torch.Tensor,
        p_h: torch.Tensor,
        p_n: torch.Tensor,
        block_states: list[torch.Tensor] | None = None,
    ):
        B, _, T = z.shape
        zn = self.in_norm(z)
        gains_raw = self.gain_proj(zn).float().clamp(-12.0, 4.0)
        base_log_gh = gains_raw[:, : self.N_BINS, :]
        base_log_gn = gains_raw[:, self.N_BINS :, :]

        anchors = self.cond_proj(zn).view(B, self.COND_CH, self.N_ANCHORS, T)
        cond = torch.einsum("fa,bcat->bcft", self.anchor_interp.to(anchors.dtype), anchors)

        src_scale = 1.0 / math.sqrt(512.0)
        ph_r, ph_i = p_h.real * src_scale, p_h.imag * src_scale
        pn_r, pn_i = p_n.real * src_scale, p_n.imag * src_scale
        ph_lm = torch.log(torch.sqrt(ph_r.square() + ph_i.square() + 1e-8) + 1e-4) * 0.25
        pn_lm = torch.log(torch.sqrt(pn_r.square() + pn_i.square() + 1e-8) + 1e-4) * 0.25
        src_feats = torch.stack([ph_r, ph_i, ph_lm, pn_r, pn_i, pn_lm], dim=1).to(cond.dtype)

        h = self.spec_in(torch.cat([cond, src_feats], dim=1))
        next_states = [] if block_states is not None else None
        for i, blk in enumerate(self.blocks):
            st_i = None if block_states is None else block_states[i]
            h, nst = blk(h, st_i)
            if next_states is not None:
                next_states.append(nst)
        h = self.out_norm(h.reshape(B, self.c_mid, self.N_BINS * T)).reshape(B, self.c_mid, self.N_BINS, T)
        out = self.phase_out(h).float()  # [B, 6, 257, T]

        # Bounded per-bin log-magnitude delta in (-3, +3) combined with base log-gain, floored at -12 (-104 dB)
        dlog_gh = 3.0 * torch.tanh(out[:, 4] / 3.0)
        dlog_gn = 3.0 * torch.tanh(out[:, 5] / 3.0)
        g_h = torch.exp((base_log_gh + dlog_gh).clamp(-12.0, 4.0))
        g_n = torch.exp((base_log_gn + dlog_gn).clamp(-12.0, 4.0))

        rh_re, rh_im = out[:, 0], out[:, 1]
        rn_re, rn_im = out[:, 2], out[:, 3]
        rh_norm = torch.sqrt(rh_re.square() + rh_im.square() + 1e-8)
        rn_norm = torch.sqrt(rn_re.square() + rn_im.square() + 1e-8)
        rh = torch.complex(rh_re / rh_norm, rh_im / rh_norm).clone()
        rn = torch.complex(rn_re / rn_norm, rn_im / rn_norm).clone()
        rh[:, 0, :] = torch.complex(rh[:, 0, :].real.sign(), torch.zeros_like(rh[:, 0, :].imag))
        rh[:, -1, :] = torch.complex(rh[:, -1, :].real.sign(), torch.zeros_like(rh[:, -1, :].imag))
        rn[:, 0, :] = torch.complex(rn[:, 0, :].real.sign(), torch.zeros_like(rn[:, 0, :].imag))
        rn[:, -1, :] = torch.complex(rn[:, -1, :].real.sign(), torch.zeros_like(rn[:, -1, :].imag))

        y_spec = (g_h * rh) * p_h + (g_n * rn) * p_n
        return y_spec, g_h, g_n, rh, rn, next_states


class H512V3Head(H512V2Head):
    """Physics-grounded Rung 3 `512/256` head fixing the `curv ~ 0.285` plateau at virtually identical MACs:

    1. Feeds bin-resolution `base_log_gh` & `base_log_gn` (exact 43 Hz formant peaks!) directly into `spec_in`.
    2. Feeds analytical cepstral minimum-phase `(cos phi_min, sin phi_min)` of `base_log_gh` into `spec_in`.
    3. Adds learned per-bin frequency embedding `freq_pos [c_mid, 257]` + learned per-bin static complex
       all-pass phase prior `static_rot_h [2, 257]` (`rh_eff = unit(static_rot_h) * rh`).
    4. Tightens `dlog_gn` bound to `+-1.5` so the noise branch cannot steal F0 harmonics during pitch shifts.
    """

    def __init__(self, in_dim: int = 256, c_mid: int = 24, c_exp: int = 48):
        super().__init__(in_dim=in_dim, c_mid=c_mid, c_exp=c_exp, complex_2d=False)
        # Input: 16 cond + 6 src_feats + 2 base_log_g + 2 min_phase (cos, sin) = 26 ch
        self.spec_in = nn.Conv2d(self.COND_CH + 10, c_mid, kernel_size=1, bias=True)
        # Per-bin learned frequency positional embedding [c_mid, 257] (~6K params)
        self.freq_pos = nn.Parameter(torch.zeros((c_mid, self.N_BINS), dtype=torch.float32))
        # Per-bin learned static complex all-pass phase prior [2, 257] (init to identity (1, 0))
        self.static_rot_h = nn.Parameter(torch.zeros((2, self.N_BINS), dtype=torch.float32))
        with torch.no_grad():
            self.static_rot_h[0].fill_(1.0)
        # Causal cepstral liftering window for 512-pt discrete Hilbert minimum phase
        w_cep = torch.zeros(512, dtype=torch.float32)
        w_cep[0] = 1.0
        w_cep[1:256] = 2.0
        w_cep[256] = 1.0
        self.register_buffer("cep_lifter", w_cep, persistent=False)

    def learned_macs_per_frame(self) -> int:
        m = self.in_dim * (2 * self.N_BINS + self.N_ANCHORS * self.COND_CH + 8)
        blk_mac = self.c_mid * 21 + 2 * self.c_mid * self.c_exp
        m += self.N_BINS * ((self.COND_CH + 10) * self.c_mid + self.n_blocks * blk_mac + self.c_mid * 6)
        return int(m)

    def _run_spectral(
        self,
        z: torch.Tensor,
        p_h: torch.Tensor,
        p_n: torch.Tensor,
        block_states: list[torch.Tensor] | None = None,
    ):
        B, _, T = z.shape
        zn = self.in_norm(z)
        gains_raw = self.gain_proj(zn).float().clamp(-12.0, 4.0)
        base_log_gh = gains_raw[:, : self.N_BINS, :]
        base_log_gn = gains_raw[:, self.N_BINS :, :]

        anchors = self.cond_proj(zn).view(B, self.COND_CH, self.N_ANCHORS, T)
        cond = torch.einsum("fa,bcat->bcft", self.anchor_interp.to(anchors.dtype), anchors)

        # Analytical causal minimum-phase features of `base_log_gh` (FP32, exact 0-frame causal!)
        cep = torch.fft.irfft(base_log_gh.transpose(1, 2), n=512, dim=-1)
        phi_min = torch.fft.rfft(cep * self.cep_lifter[None, None, :], n=512, dim=-1).transpose(1, 2).imag
        mp_cos = torch.cos(phi_min)
        mp_sin = torch.sin(phi_min)

        src_scale = 1.0 / math.sqrt(512.0)
        ph_r, ph_i = p_h.real * src_scale, p_h.imag * src_scale
        pn_r, pn_i = p_n.real * src_scale, p_n.imag * src_scale
        ph_lm = torch.log(torch.sqrt(ph_r.square() + ph_i.square() + 1e-8) + 1e-4) * 0.25
        pn_lm = torch.log(torch.sqrt(pn_r.square() + pn_i.square() + 1e-8) + 1e-4) * 0.25
        env_h = base_log_gh * 0.25
        env_n = base_log_gn * 0.25
        extra_feats = torch.stack(
            [ph_r, ph_i, ph_lm, pn_r, pn_i, pn_lm, env_h, env_n, mp_cos, mp_sin], dim=1
        ).to(cond.dtype)

        h = self.spec_in(torch.cat([cond, extra_feats], dim=1)) + self.freq_pos[None, :, :, None].to(cond.dtype)
        next_states = [] if block_states is not None else None
        for i, blk in enumerate(self.blocks):
            st_i = None if block_states is None else block_states[i]
            h, nst = blk(h, st_i)
            if next_states is not None:
                next_states.append(nst)
        h = self.out_norm(h.reshape(B, self.c_mid, self.N_BINS * T)).reshape(B, self.c_mid, self.N_BINS, T)
        out = self.phase_out(h).float()

        dlog_gh = 3.0 * torch.tanh(out[:, 4] / 3.0)
        dlog_gn = 1.5 * torch.tanh(out[:, 5] / 1.5)
        g_h = torch.exp((base_log_gh + dlog_gh).clamp(-12.0, 4.0))
        g_n = torch.exp((base_log_gn + dlog_gn).clamp(-12.0, 4.0))

        # Combine learned static per-bin all-pass dispersion prior with dynamic 2D ConvNeXt phase rotation
        sr = self.static_rot_h.float()
        sr_norm = torch.sqrt(sr[0].square() + sr[1].square() + 1e-8)
        sr_c = torch.complex(sr[0] / sr_norm, sr[1] / sr_norm)[None, :, None]

        rh_re, rh_im = out[:, 0], out[:, 1]
        rn_re, rn_im = out[:, 2], out[:, 3]
        rh_norm = torch.sqrt(rh_re.square() + rh_im.square() + 1e-8)
        rn_norm = torch.sqrt(rn_re.square() + rn_im.square() + 1e-8)
        rh = (torch.complex(rh_re / rh_norm, rh_im / rh_norm) * sr_c).clone()
        rn = torch.complex(rn_re / rn_norm, rn_im / rn_norm).clone()
        rh[:, 0, :] = torch.complex(rh[:, 0, :].real.sign(), torch.zeros_like(rh[:, 0, :].imag))
        rh[:, -1, :] = torch.complex(rh[:, -1, :].real.sign(), torch.zeros_like(rh[:, -1, :].imag))
        rn[:, 0, :] = torch.complex(rn[:, 0, :].real.sign(), torch.zeros_like(rn[:, 0, :].imag))
        rn[:, -1, :] = torch.complex(rn[:, -1, :].real.sign(), torch.zeros_like(rn[:, -1, :].imag))

        y_spec = (g_h * rh) * p_h + (g_n * rn) * p_n
        return y_spec, g_h, g_n, rh, rn, next_states


@dataclass
class H512Hop128State:
    src: SourceState
    harm_tail: torch.Tensor      # [B, 384]
    noise_tail: torch.Tensor     # [B, 384]
    up_state: torch.Tensor
    block_states: list[torch.Tensor]
    ola_buf: torch.Tensor        # [B, 384]
    ola_primes: int
    last_gh: torch.Tensor | None
    last_gn: torch.Tensor | None
    last_rh: torch.Tensor | None
    last_rn: torch.Tensor | None


class H512Hop128Head(nn.Module):
    """75%-overlap `512/128` periodic-Hann causal STFT head (`2x` subframes/mel, ZERO rectangular staircase!).

    Fixes both perceptual artifacts caught on `512/256`:
    - Eliminates the `64`-sample rectangular sub-frame gain staircase (`344.5 Hz` / `1,378 Hz` aliasing).
    - Uses textbook 75%-overlap periodic Hann STFT (`hop=128 = 5.8 ms`, `n_fft=512 = 43 Hz` bins) to prevent
      50%-overlap circular STFT time-aliasing while keeping full harmonic separation and crisp transients.
    """

    LOOKAHEAD_SAMPLES = 384
    N_BINS = 257
    N_ANCHORS = 33
    COND_CH = 16

    def __init__(self, in_dim: int = 256, c_mid: int = 24, c_exp: int = 48):
        super().__init__()
        self.in_dim = in_dim
        self.c_mid = c_mid
        self.c_exp = c_exp
        self.block_specs = ((3, 7, 1, 1), (3, 7, 1, 2), (3, 7, 2, 4))
        self.n_blocks = len(self.block_specs)

        self.in_norm = RMSNorm(in_dim, channel_first=True)
        # Strictly causal 2x channel-to-time upsampler + k=3 causal depthwise continuity filter
        self.up_proj = nn.Conv1d(in_dim, in_dim * 2, 1, bias=False)
        self.up_dw = CausalDepthwiseConv1d(in_dim, kernel_size=3, dilation=1)
        self.sub_norm = RMSNorm(in_dim, channel_first=True)

        self.gain_proj = nn.Conv1d(in_dim, 2 * self.N_BINS, 1, bias=True)
        self.cond_proj = nn.Conv1d(in_dim, self.N_ANCHORS * self.COND_CH, 1, bias=False)
        nn.init.constant_(self.gain_proj.bias, -4.0)

        self.spec_in = nn.Conv2d(self.COND_CH + 10, c_mid, kernel_size=1, bias=True)
        self.freq_pos = nn.Parameter(torch.zeros((c_mid, self.N_BINS), dtype=torch.float32))
        self.static_rot_h = nn.Parameter(torch.zeros((2, self.N_BINS), dtype=torch.float32))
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

        mat = torch.zeros((self.N_BINS, self.N_ANCHORS), dtype=torch.float32)
        for f in range(self.N_BINS):
            pos = f * (self.N_ANCHORS - 1) / float(self.N_BINS - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, self.N_ANCHORS - 1)
            frac = pos - lo
            mat[f, lo] += 1.0 - frac
            mat[f, hi] += frac
        self.register_buffer("anchor_interp", mat, persistent=False)

        w_cep = torch.zeros(512, dtype=torch.float32)
        w_cep[0] = 1.0
        w_cep[1:256] = 2.0
        w_cep[256] = 1.0
        self.register_buffer("cep_lifter", w_cep, persistent=False)

    def learned_macs_per_frame(self) -> int:
        # 1 mel frame = 2 subframes at hop=128
        m = self.in_dim * (self.in_dim * 2)
        blk_mac = self.c_mid * 21 + 2 * self.c_mid * self.c_exp
        per_sub = (
            self.in_dim * 3
            + self.in_dim * (2 * self.N_BINS + self.N_ANCHORS * self.COND_CH)
            + self.N_BINS * ((self.COND_CH + 10) * self.c_mid + self.n_blocks * blk_mac + self.c_mid * 6)
        )
        return int(m + 2 * per_sub)

    def _run_spectral(
        self,
        z: torch.Tensor,          # [B, 256, T]
        p_h: torch.Tensor,        # [B, 257, 2*T] complex64
        p_n: torch.Tensor,        # [B, 257, 2*T] complex64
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
        base_log_gh = gains_raw[:, : self.N_BINS, :]
        base_log_gn = gains_raw[:, self.N_BINS :, :]

        anchors = self.cond_proj(u).view(B, self.COND_CH, self.N_ANCHORS, S)
        cond = torch.einsum("fa,bcas->bcfs", self.anchor_interp.to(anchors.dtype), anchors)

        cep = torch.fft.irfft(base_log_gh.transpose(1, 2), n=512, dim=-1)
        phi_min = torch.fft.rfft(cep * self.cep_lifter[None, None, :], n=512, dim=-1).transpose(1, 2).imag
        mp_cos = torch.cos(phi_min)
        mp_sin = torch.sin(phi_min)

        src_scale = 1.0 / math.sqrt(512.0)
        ph_r, ph_i = p_h.real * src_scale, p_h.imag * src_scale
        pn_r, pn_i = p_n.real * src_scale, p_n.imag * src_scale
        ph_lm = torch.log(torch.sqrt(ph_r.square() + ph_i.square() + 1e-8) + 1e-4) * 0.25
        pn_lm = torch.log(torch.sqrt(pn_r.square() + pn_i.square() + 1e-8) + 1e-4) * 0.25
        extra = torch.stack(
            [ph_r, ph_i, ph_lm, pn_r, pn_i, pn_lm, base_log_gh * 0.25, base_log_gn * 0.25, mp_cos, mp_sin], dim=1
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

        dlog_gh = 3.0 * torch.tanh(out[:, 4] / 3.0)
        dlog_gn = 1.5 * torch.tanh(out[:, 5] / 1.5)
        g_h = torch.exp((base_log_gh + dlog_gh).clamp(-12.0, 4.0))
        g_n = torch.exp((base_log_gn + dlog_gn).clamp(-12.0, 4.0))

        sr = self.static_rot_h.float()
        sr_norm = torch.sqrt(sr[0].square() + sr[1].square() + 1e-8)
        sr_c = torch.complex(sr[0] / sr_norm, sr[1] / sr_norm)[None, :, None]

        rh_re, rh_im = out[:, 0], out[:, 1]
        rn_re, rn_im = out[:, 2], out[:, 3]
        rh_norm = torch.sqrt(rh_re.square() + rh_im.square() + 1e-8)
        rn_norm = torch.sqrt(rn_re.square() + rn_im.square() + 1e-8)
        rh = (torch.complex(rh_re / rh_norm, rh_im / rh_norm) * sr_c).clone()
        rn = torch.complex(rn_re / rn_norm, rn_im / rn_norm).clone()
        rh[:, 0, :] = torch.complex(rh[:, 0, :].real.sign(), torch.zeros_like(rh[:, 0, :].imag))
        rh[:, -1, :] = torch.complex(rh[:, -1, :].real.sign(), torch.zeros_like(rh[:, -1, :].imag))
        rn[:, 0, :] = torch.complex(rn[:, 0, :].real.sign(), torch.zeros_like(rn[:, 0, :].imag))
        rn[:, -1, :] = torch.complex(rn[:, -1, :].real.sign(), torch.zeros_like(rn[:, -1, :].imag))

        y_spec = (g_h * rh) * p_h + (g_n * rn) * p_n
        return y_spec, g_h, g_n, rh, rn, next_up, next_bs

    def forward(
        self,
        z: torch.Tensor,
        f0_hz: torch.Tensor,
        voiced: torch.Tensor,
        seeds: list[int],
        src_state: SourceState | None = None,
    ) -> torch.Tensor:
        harm, noise, _ = synthesize_harmonic_and_noise(f0_hz, voiced, seeds, state=src_state)
        p_h = CausalHannSTFT512Hop128.analysis_full(harm)
        p_n = CausalHannSTFT512Hop128.analysis_full(noise)
        y_spec, g_h, g_n, rh, rn, _, _ = self._run_spectral(z, p_h, p_n, None, None)

        # Exact 3-subframe EOS flush matching streaming (3 * 128 = 384 zeros after last sample)
        zeros = torch.zeros((harm.shape[0], 384), dtype=harm.dtype, device=harm.device)
        htail = F.pad(harm, (384, 0))[:, -384:]
        ntail = F.pad(noise, (384, 0))[:, -384:]
        eos_h, _ = CausalHannSTFT512Hop128.analysis_step(zeros, htail)
        eos_n, _ = CausalHannSTFT512Hop128.analysis_step(zeros, ntail)
        eos_specs = (g_h[:, :, -1:] * rh[:, :, -1:]) * eos_h + (g_n[:, :, -1:] * rn[:, :, -1:]) * eos_n
        pcm = CausalHannSTFT512Hop128.synthesis_full(y_spec, eos_specs=eos_specs)
        return pcm.unsqueeze(1)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> H512Hop128State:
        return H512Hop128State(
            src=init_source_state(batch_size, device),
            harm_tail=torch.zeros((batch_size, 384), dtype=torch.float32, device=device),
            noise_tail=torch.zeros((batch_size, 384), dtype=torch.float32, device=device),
            up_state=self.up_dw.init_state(batch_size, device, dtype),
            block_states=[b.init_state(batch_size, self.N_BINS, device, dtype) for b in self.blocks],
            ola_buf=torch.zeros((batch_size, 384), dtype=torch.float32, device=device),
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
        st: H512Hop128State,
    ) -> tuple[torch.Tensor, H512Hop128State]:
        harm, noise, next_src = synthesize_harmonic_and_noise(f0_chunk, v_chunk, seeds, state=st.src)
        p_h, next_ht = CausalHannSTFT512Hop128.analysis_step(harm, st.harm_tail)
        p_n, next_nt = CausalHannSTFT512Hop128.analysis_step(noise, st.noise_tail)
        y_spec, g_h, g_n, rh, rn, next_up, next_bs = self._run_spectral(z_chunk, p_h, p_n, st.up_state, st.block_states)
        pcm, next_ola, next_primes = CausalHannSTFT512Hop128.synthesis_step(y_spec, st.ola_buf, st.ola_primes)
        return pcm.unsqueeze(1), H512Hop128State(
            src=next_src,
            harm_tail=next_ht,
            noise_tail=next_nt,
            up_state=next_up,
            block_states=next_bs,
            ola_buf=next_ola,
            ola_primes=next_primes,
            last_gh=g_h[:, :, -1:].detach().clone(),
            last_gn=g_n[:, :, -1:].detach().clone(),
            last_rh=rh[:, :, -1:].detach().clone(),
            last_rn=rn[:, :, -1:].detach().clone(),
        )

    def stream_flush(self, st: H512Hop128State) -> torch.Tensor:
        if st.ola_primes == 0 or st.last_gh is None:
            return torch.empty((st.ola_buf.shape[0], 1, 0), dtype=torch.float32, device=st.ola_buf.device)
        zeros = torch.zeros_like(st.harm_tail)
        eos_h, _ = CausalHannSTFT512Hop128.analysis_step(zeros, st.harm_tail)
        eos_n, _ = CausalHannSTFT512Hop128.analysis_step(zeros, st.noise_tail)
        eos_specs = (st.last_gh * st.last_rh) * eos_h + (st.last_gn * st.last_rn) * eos_n
        pcm = CausalHannSTFT512Hop128.synthesis_flush(eos_specs, st.ola_buf, st.ola_primes)
        return pcm.unsqueeze(1)


def build_waveform_head(head_name: str, in_dim: int = 256) -> nn.Module:
    if head_name == "h512_subgain":
        return H512SubGainHead(in_dim=in_dim)
    if head_name == "h512_v2_real":
        return H512V2Head(in_dim=in_dim, complex_2d=False)
    if head_name == "h512_v2_complex":
        return H512V2Head(in_dim=in_dim, complex_2d=True)
    if head_name == "h512_v3_real":
        return H512V3Head(in_dim=in_dim)
    if head_name == "h512_v3_wide":
        return H512V3Head(in_dim=in_dim, c_mid=32, c_exp=64)
    if head_name == "h512_hop128":
        return H512Hop128Head(in_dim=in_dim, c_mid=24, c_exp=48)
    if head_name == "h256_4x":
        return H256FourXHead(in_dim=in_dim)
    if head_name == "slim_nsf_mrf":
        return SlimNsfMrfHead(in_dim=in_dim)
    raise ValueError(f"Unknown waveform head: {head_name!r}")
