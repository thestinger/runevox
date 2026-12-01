"""Strictly-causal deterministic harmonic+noise excitation and exact chunk-invariant STFT/OLA primitives.

Design guarantees:
- Float64 wrapping phase accumulator driven strictly causally from frame-rate F0 (`f0_{t-1} -> f0_t`).
- Band-limited additive harmonics up to `0.49 * Fs` with smooth `cos^2` rolloff over `0.45..0.49 * Fs`,
  computed per-sample via trigonometric recurrence (`e^{j*h*phi}`) with raised-cosine voicing amplitude
  ramp so unvoiced/silent intervals produce exact 0.0 periodic energy.
- Stateless SplitMix64 counter-based noise indexed by `(seed, abs_sample_idx)` so chunked vs full
  synthesis produces bit-identical excitation regardless of chunk boundaries.
- Exact trailing-hop `512/256` sine-window (`sin(pi*(n+0.5)/512)`) and `256/64` periodic-Hann
  causal analysis/synthesis STFT + StreamingOLA with `<= 1e-6` identity reconstruction parity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 22_050
HOP_LENGTH = 256
F0_MIN_HZ = 65.0
F0_MAX_HZ = 550.0
MAX_HARMONICS = int((0.49 * SAMPLE_RATE) // F0_MIN_HZ)  # 166


def sine_window(n_fft: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Symmetric COLA sine window `sin(pi * (n + 0.5) / n_fft)` whose squared 50%-overlap sum is identically 1."""
    idx = torch.arange(n_fft, device=device, dtype=torch.float64) + 0.5
    return torch.sin(math.pi * idx / float(n_fft)).to(dtype)


def periodic_hann_window(n_fft: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Periodic Hann window for 75%-overlap (`hop = n_fft / 4`) exact OLA (`sum(w^2) = 1.5`)."""
    idx = torch.arange(n_fft, device=device, dtype=torch.float64)
    return (0.5 - 0.5 * torch.cos(2.0 * math.pi * idx / float(n_fft))).to(dtype)


def counter_noise_f32(
    sample_start: int,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Stateless deterministic uniform-to-triangular/Gaussian-like unit-RMS noise keyed by `(seed, sample_idx)`.

    Uses two SplitMix64 rounds per sample (Box-Muller-free Irwin-Hall sum of 3 uniforms -> zero mean,
    unit variance, bounded in `[-sqrt(3), +sqrt(3)]`, identically reproducible in `#![forbid(unsafe_code)]` Rust).
    Returns `[num_samples]` float32 on `device`.
    """
    if num_samples <= 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    idx = np.arange(sample_start, sample_start + num_samples, dtype=np.uint64)
    s = np.uint64(seed & 0xFFFF_FFFF_FFFF_FFFF)
    acc = np.zeros(num_samples, dtype=np.float64)
    # 3 independent SplitMix64 streams summed and scaled to unit variance (1/12 * 3 = 1/4 -> scale by 2.0)
    with np.errstate(over="ignore"):
        for k in range(3):
            c_k = np.uint64(((k + 1) * 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF)
            z = idx + s + c_k
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58_476D_1CE4_E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D0_49BB_1331_11EB)
            z = z ^ (z >> np.uint64(31))
            # Top 24 bits -> [0, 1)
            u = ((z >> np.uint64(40)).astype(np.float64) * (1.0 / float(1 << 24))) - 0.5
            acc += u
    # Variance of sum of 3 Uniform(-0.5, 0.5) is 3/12 = 0.25 -> multiply by 2.0 for unit RMS
    noise = (acc * 2.0).astype(np.float32)
    return torch.from_numpy(noise).to(device=device)


def counter_noise_batch(
    batch_starts: list[int] | np.ndarray,
    num_samples: int,
    seeds: list[int] | np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Batched counter-based deterministic noise `[B, num_samples]`."""
    rows = [
        counter_noise_f32(int(st), num_samples, int(sd), device)
        for st, sd in zip(batch_starts, seeds, strict=True)
    ]
    return torch.stack(rows, dim=0)


@dataclass
class SourceState:
    """Exact streaming state for the causal harmonic+noise source."""
    phase_f64: torch.Tensor      # [B] float64 in [0, 2*pi)
    prev_f0_hz: torch.Tensor     # [B] float32
    prev_voiced: torch.Tensor    # [B] float32 in [0, 1]
    sample_index: int            # absolute sample counter (multiple of HOP_LENGTH)
    started: torch.Tensor | bool = False  # [B] bool tensor (or scalar bool for backwards callers)


def init_source_state(batch_size: int, device: torch.device) -> SourceState:
    return SourceState(
        phase_f64=torch.zeros((batch_size,), dtype=torch.float64, device=device),
        prev_f0_hz=torch.full((batch_size,), 180.0, dtype=torch.float32, device=device),
        prev_voiced=torch.zeros((batch_size,), dtype=torch.float32, device=device),
        sample_index=0,
        started=torch.zeros((batch_size,), dtype=torch.bool, device=device),
    )


def _raised_cosine_ramp(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    t = (torch.arange(1, n + 1, device=device, dtype=torch.float64) / float(n))
    return (0.5 - 0.5 * torch.cos(math.pi * t)).to(dtype)


def synthesize_harmonic_and_noise(
    f0_hz: torch.Tensor,         # [B, T] float32 Hz
    voiced: torch.Tensor,        # [B, T] float32 in [0, 1]
    seeds: list[int] | np.ndarray,
    state: SourceState | None = None,
    hop: int = HOP_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor, SourceState]:
    """Generate strictly-causal band-limited harmonic pulse `e [B, T*hop]` and counter noise `u [B, T*hop]`.

    Uses exact `float64` phase accumulation across frame boundaries so 1-frame streaming, grouped
    chunks, and full-utterance execution agree to `<= 1e-6`.
    """
    B, T = f0_hz.shape
    dev = f0_hz.device
    if state is None:
        st = init_source_state(B, dev)
    else:
        st_started = (
            state.started.clone().to(device=dev, dtype=torch.bool)
            if isinstance(state.started, torch.Tensor)
            else torch.full((B,), bool(state.started), dtype=torch.bool, device=dev)
        )
        st = SourceState(
            phase_f64=state.phase_f64.clone(),
            prev_f0_hz=state.prev_f0_hz.clone(),
            prev_voiced=state.prev_voiced.clone(),
            sample_index=state.sample_index,
            started=st_started,
        )

    if T == 0:
        empty = torch.empty((B, 0), dtype=torch.float32, device=dev)
        return empty, empty, st

    f0_clamped = f0_hz.float().clamp(F0_MIN_HZ, F0_MAX_HZ)
    v_clamped = voiced.float().clamp(0.0, 1.0)

    # First frame of an utterance holds frame 0's F0 (no jump from dummy 180 Hz) while ramping voicing from 0.
    started_mask = (
        st.started.to(device=dev, dtype=torch.bool)
        if isinstance(st.started, torch.Tensor)
        else torch.full((B,), bool(st.started), dtype=torch.bool, device=dev)
    )
    prev_f0 = torch.where(started_mask, st.prev_f0_hz, f0_clamped[:, 0])
    prev_v = st.prev_voiced

    v_pad = torch.cat([prev_v[:, None], v_clamped], dim=1)     # [B, T+1]

    # Chirp-free strictly-causal F0 boundary handling (eliminates 65 Hz <-> 230 Hz laser-chirps at V/UV edges!):
    # - When a frame is unvoiced (v_t < 0.5), hold the previous voiced F0 so the fade-out ramp stays on pitch.
    # - When speech transitions UV -> V (v_{t-1} < 0.5 and v_t >= 0.5), start the fade-in ramp at cur_f0 directly
    #   rather than slewing up from dummy 65 Hz!
    # - Only interpolate prev_f0 -> cur_f0 when BOTH frames are voiced (v_{t-1} >= 0.5 and v_t >= 0.5).
    f0_start_list = []
    f0_end_list = []
    cur_prev_f0 = prev_f0
    for t in range(T):
        vt = v_clamped[:, t]
        vp = v_pad[:, t]
        is_v = vt >= 0.5
        was_v = vp >= 0.5
        ft = torch.where(is_v, f0_clamped[:, t], cur_prev_f0)
        f_start = torch.where(is_v & (~was_v), ft, cur_prev_f0)
        f0_start_list.append(f_start)
        f0_end_list.append(ft)
        cur_prev_f0 = ft
    f0_start = torch.stack(f0_start_list, dim=1)  # [B, T]
    f0_end = torch.stack(f0_end_list, dim=1)      # [B, T]

    # Sample-rate causal interpolation inside each hop: alpha in (0, 1]
    alpha = (torch.arange(1, hop + 1, device=dev, dtype=torch.float64) / float(hop))[None, None, :]  # [1, 1, hop]
    f0_s = (f0_start[:, :, None].double() * (1.0 - alpha) + f0_end[:, :, None].double() * alpha).reshape(B, T * hop)
    rc = _raised_cosine_ramp(hop, dev, torch.float64)[None, None, :]
    v_s = (v_pad[:, :-1, None].double() * (1.0 - rc) + v_pad[:, 1:, None].double() * rc).reshape(B, T * hop)

    # Exact float64 phase accumulation with per-frame wrapping matching Rust streaming loop.
    # Doing sequential per-frame wrap keeps phase values in [0, 2*pi) so float64 precision never drifts
    # between full-utterance and 1-frame chunked execution!
    dphi = (2.0 * math.pi / float(SAMPLE_RATE)) * f0_s.view(B, T, hop)  # [B, T, hop]
    phases = torch.empty((B, T, hop), dtype=torch.float64, device=dev)
    cur_phi = st.phase_f64.clone()
    two_pi = 2.0 * math.pi
    for t in range(T):
        frame_phi = torch.cumsum(dphi[:, t, :], dim=-1) + cur_phi[:, None]
        frame_phi = torch.remainder(frame_phi, two_pi)
        phases[:, t, :] = frame_phi
        cur_phi = frame_phi[:, -1]
    phi_s = phases.reshape(B, T * hop)  # [B, L] in [0, 2*pi)

    # Band-limited additive harmonics up to 0.49 * Fs with smooth cos^2 anti-aliasing taper over 0.45..0.49 * Fs
    # Normalize by sqrt(N_active) so harmonic RMS stays O(1) across F0 = 65..550 Hz.
    nyq_lo = 0.45 * float(SAMPLE_RATE)
    nyq_hi = 0.49 * float(SAMPLE_RATE)
    h_idx = torch.arange(1, MAX_HARMONICS + 1, device=dev, dtype=torch.float32)  # [H]

    # Compute in chunks of samples to keep peak VRAM small during training batches
    L = T * hop
    harm_out = torch.zeros((B, L), dtype=torch.float32, device=dev)
    f0_f32 = f0_s.float()
    v_f32 = v_s.float()
    phi_f32 = phi_s.float()

    # Exact vectorized sum over harmonics in chunks of 32 harmonics (fast on RTX 5090 & exact to ~1e-6)
    f0_min_batch = float(f0_f32.min().item())
    h_max_eff = min(MAX_HARMONICS, max(1, int(nyq_hi // max(f0_min_batch, F0_MIN_HZ))))
    active_count = torch.zeros((B, L), dtype=torch.float32, device=dev)
    for h0 in range(0, h_max_eff, 32):
        hc = h_idx[h0 : min(h0 + 32, h_max_eff)]  # [C]
        freqs = f0_f32[:, :, None] * hc[None, None, :]  # [B, L, C]
        taper = torch.where(
            freqs <= nyq_lo,
            torch.ones_like(freqs),
            torch.where(
                freqs >= nyq_hi,
                torch.zeros_like(freqs),
                torch.cos(0.5 * math.pi * (freqs - nyq_lo) / (nyq_hi - nyq_lo)).square(),
            ),
        )
        # Gentle 1/sqrt(h) tilt gives rich upper harmonics without harsh Nyquist aliasing
        amp = taper * torch.rsqrt(hc)[None, None, :]
        active_count += (amp * amp).sum(dim=-1)
        harm_out += (amp * torch.cos(phi_f32[:, :, None] * hc[None, None, :])).sum(dim=-1)

    # Scale to ~unit RMS when voiced, exact 0.0 when v_f32 == 0
    rms_norm = torch.sqrt(0.5 * active_count).clamp_min(1.0)
    harm = (harm_out / rms_norm) * v_f32

    noise = counter_noise_batch([st.sample_index] * B, L, seeds, dev)

    next_st = SourceState(
        phase_f64=cur_phi,
        prev_f0_hz=cur_prev_f0.detach().clone(),
        prev_voiced=v_clamped[:, -1].detach().clone(),
        sample_index=st.sample_index + L,
        started=torch.ones((B,), dtype=torch.bool, device=dev),
    )
    return harm, noise, next_st


class CausalSineSTFT512:
    """Exact trailing-hop `n_fft=512, hop=256` sine-window causal STFT + StreamingOLA.

    For mel frame `t` (samples `[t*256, (t+1)*256)`):
    - Analysis window covers trailing 512 samples `[(t-1)*256, (t+1)*256)` (starts with 256 zero samples).
      Zero future analysis lookahead!
    - Synthesis OLA multiplies `irfft(512)` by the identical sine window (`w^2` sums to 1.0 across 50% overlap):
      hop `t` finalizes the 256 samples of `[t*256 - 256, t*256)` (except frame 0 which only primes the tail).
    - Flush appends one trailing synthesis frame (holding last transfer coefficients with zero source tail)
      to emit the final 256 samples, so an utterance of `T` mel frames produces exact `T * 256` samples!
    """

    N_FFT = 512
    HOP = 256
    N_BINS = 257

    @staticmethod
    def analysis_full(x: torch.Tensor) -> torch.Tensor:
        """Full-utterance trailing-hop analysis STFT: `[B, T*256] -> [B, 257, T]` complex64."""
        B, L = x.shape
        assert L % 256 == 0, f"expected multiple of 256 samples, got {L}"
        T = L // 256
        if T == 0:
            return torch.empty((B, 257, 0), dtype=torch.complex64, device=x.device)
        win = sine_window(512, device=x.device, dtype=torch.float32)
        x_pad = F.pad(x.float(), (256, 0))  # prepend 256 zeros
        frames = x_pad.unfold(-1, 512, 256) * win[None, None, :]  # [B, T, 512]
        spec = torch.fft.rfft(frames, n=512, dim=-1)  # [B, T, 257]
        return spec.transpose(1, 2)  # [B, 257, T]

    @staticmethod
    def synthesis_full(spec: torch.Tensor, eos_spec: torch.Tensor | None = None) -> torch.Tensor:
        """Full-utterance exact OLA synthesis: `spec [B, 257, T]` (+ optional `eos_spec [B, 257, 1]`) -> `[B, T*256]`.

        Note: `spec[..., t]` covers samples `[(t-1)*256, (t+1)*256)`.
        Output samples `[0, T*256)` receive:
        - `[0, 256)`: second half of frame 0 + first half of frame 1
        - ...
        - `[(T-1)*256, T*256)`: second half of frame T-1 + first half of `eos_spec` (or zeros if None).
        """
        B, F_bins, T = spec.shape
        assert F_bins == 257
        if T == 0:
            return torch.empty((B, 0), dtype=torch.float32, device=spec.device)
        win = sine_window(512, device=spec.device, dtype=torch.float32)
        if eos_spec is None:
            eos = torch.zeros((B, 257, 1), dtype=spec.dtype, device=spec.device)
        else:
            eos = eos_spec
        all_spec = torch.cat([spec, eos], dim=-1)  # [B, 257, T+1]
        # irfft over frequency dim -> [B, T+1, 512]
        td = torch.fft.irfft(all_spec.transpose(1, 2), n=512, dim=-1) * win[None, None, :]
        # Exact 50% overlap-add: output hop k (k=0..T-1) = td[:, k, 256:] + td[:, k+1, :256]
        out = td[:, :-1, 256:] + td[:, 1:, :256]  # [B, T, 256]
        return out.reshape(B, T * 256)

    @staticmethod
    def analysis_step(x_chunk: torch.Tensor, prev_tail: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Streaming analysis step: `x_chunk [B, C*256]`, `prev_tail [B, 256]` -> `spec [B, 257, C]`, `next_tail [B, 256]`."""
        B, L = x_chunk.shape
        assert L % 256 == 0
        C = L // 256
        if C == 0:
            return torch.empty((B, 257, 0), dtype=torch.complex64, device=x_chunk.device), prev_tail
        win = sine_window(512, device=x_chunk.device, dtype=torch.float32)
        cat = torch.cat([prev_tail, x_chunk.float()], dim=-1)  # [B, (C+1)*256]
        frames = cat.unfold(-1, 512, 256) * win[None, None, :]  # [B, C, 512]
        spec = torch.fft.rfft(frames, n=512, dim=-1).transpose(1, 2)  # [B, 257, C]
        next_tail = cat[:, -256:].detach().clone()
        return spec, next_tail

    @staticmethod
    def synthesis_step(
        spec_chunk: torch.Tensor,
        ola_tail: torch.Tensor,
        started: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Streaming OLA synthesis step: returns finalized samples (`(C-1)*256` on first call, `C*256` thereafter)."""
        B, F_bins, C = spec_chunk.shape
        assert F_bins == 257
        if C == 0:
            return torch.empty((B, 0), dtype=torch.float32, device=spec_chunk.device), ola_tail, started
        win = sine_window(512, device=spec_chunk.device, dtype=torch.float32)
        td = torch.fft.irfft(spec_chunk.transpose(1, 2), n=512, dim=-1) * win[None, None, :]  # [B, C, 512]
        outs = []
        tail = ola_tail
        st_flag = started
        for i in range(C):
            if st_flag:
                outs.append(tail + td[:, i, :256])
            else:
                st_flag = True
            tail = td[:, i, 256:]
        pcm = torch.cat(outs, dim=-1) if outs else torch.empty((B, 0), dtype=torch.float32, device=spec_chunk.device)
        return pcm, tail.detach().clone(), st_flag

    @staticmethod
    def synthesis_flush(
        eos_spec: torch.Tensor,
        ola_tail: torch.Tensor,
        started: bool,
    ) -> torch.Tensor:
        """Emit final 256 samples at end-of-utterance."""
        if not started:
            return torch.empty((ola_tail.shape[0], 0), dtype=torch.float32, device=ola_tail.device)
        win = sine_window(512, device=eos_spec.device, dtype=torch.float32)
        td = torch.fft.irfft(eos_spec.transpose(1, 2), n=512, dim=-1) * win[None, None, :]  # [B, 1, 512]
        return ola_tail + td[:, 0, :256]


class CausalHannSTFT256Hop64:
    """Exact trailing-hop `n_fft=256, hop=64` periodic-Hann causal STFT + StreamingOLA (4 subframes/mel).

    For subframe `s` (samples `[s*64, (s+1)*64)`):
    - Analysis window covers trailing 256 samples `[(s-3)*64, (s+1)*64)` (prepended with 192 zero samples).
    - Synthesis OLA uses squared periodic-Hann (`sum_{k=0}^3 w[k*64+r]^2 = 1.5` everywhere -> divide by 1.5),
      giving exact 192-sample (`0.75` mel frame) lookahead and `<= 1e-6` chunk invariance!
    """

    N_FFT = 256
    HOP = 64
    N_BINS = 129
    WIN_SQ_SUM = 1.5

    @staticmethod
    def analysis_full(x: torch.Tensor) -> torch.Tensor:
        """`[B, S*64] -> [B, 129, S]` complex64."""
        B, L = x.shape
        assert L % 64 == 0
        S = L // 64
        if S == 0:
            return torch.empty((B, 129, 0), dtype=torch.complex64, device=x.device)
        win = periodic_hann_window(256, device=x.device, dtype=torch.float32)
        x_pad = F.pad(x.float(), (192, 0))
        frames = x_pad.unfold(-1, 256, 64) * win[None, None, :]  # [B, S, 256]
        return torch.fft.rfft(frames, n=256, dim=-1).transpose(1, 2)  # [B, 129, S]

    @staticmethod
    def synthesis_full(spec: torch.Tensor, eos_specs: torch.Tensor | None = None) -> torch.Tensor:
        """`spec [B, 129, S]` (+ optional `eos_specs [B, 129, 3]`) -> `[B, S*64]`."""
        B, F_bins, S = spec.shape
        assert F_bins == 129
        if S == 0:
            return torch.empty((B, 0), dtype=torch.float32, device=spec.device)
        win = periodic_hann_window(256, device=spec.device, dtype=torch.float32)
        eos = torch.zeros((B, 129, 3), dtype=spec.dtype, device=spec.device) if eos_specs is None else eos_specs
        all_spec = torch.cat([spec, eos], dim=-1)  # [B, 129, S+3]
        td = torch.fft.irfft(all_spec.transpose(1, 2), n=256, dim=-1) * (win / CausalHannSTFT256Hop64.WIN_SQ_SUM)[None, None, :]
        # Output hop k (k=0..S-1) sums td[:, k, 192:256] + td[:, k+1, 128:192] + td[:, k+2, 64:128] + td[:, k+3, 0:64]
        out = (
            td[:, 0:S, 192:256]
            + td[:, 1 : S + 1, 128:192]
            + td[:, 2 : S + 2, 64:128]
            + td[:, 3 : S + 3, 0:64]
        )
        return out.reshape(B, S * 64)

    @staticmethod
    def analysis_step(x_chunk: torch.Tensor, prev_tail: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`x_chunk [B, C*64]`, `prev_tail [B, 192]` -> `spec [B, 129, C]`, `next_tail [B, 192]`."""
        B, L = x_chunk.shape
        assert L % 64 == 0
        C = L // 64
        if C == 0:
            return torch.empty((B, 129, 0), dtype=torch.complex64, device=x_chunk.device), prev_tail
        win = periodic_hann_window(256, device=x_chunk.device, dtype=torch.float32)
        cat = torch.cat([prev_tail, x_chunk.float()], dim=-1)
        frames = cat.unfold(-1, 256, 64) * win[None, None, :]
        spec = torch.fft.rfft(frames, n=256, dim=-1).transpose(1, 2)
        return spec, cat[:, -192:].detach().clone()

    @staticmethod
    def synthesis_step(
        spec_chunk: torch.Tensor,
        ola_buf: torch.Tensor,  # [B, 192]
        emitted_primes: int,    # 0..3 (first 3 frames prime the 192-sample delay)
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        B, F_bins, C = spec_chunk.shape
        assert F_bins == 129
        if C == 0:
            return torch.empty((B, 0), dtype=torch.float32, device=spec_chunk.device), ola_buf, emitted_primes
        win = periodic_hann_window(256, device=spec_chunk.device, dtype=torch.float32)
        td = torch.fft.irfft(spec_chunk.transpose(1, 2), n=256, dim=-1) * (win / CausalHannSTFT256Hop64.WIN_SQ_SUM)[None, None, :]
        buf = ola_buf.clone()
        primes = emitted_primes
        outs = []
        for i in range(C):
            # Add td[:, i, :192] onto buf, then emit buf[:, :64] once primed (primes >= 3)
            cur = torch.cat([buf + td[:, i, :192], td[:, i, 192:256]], dim=-1)  # [B, 256]
            if primes >= 3:
                outs.append(cur[:, :64])
            else:
                primes += 1
            buf = cur[:, 64:]
        pcm = torch.cat(outs, dim=-1) if outs else torch.empty((B, 0), dtype=torch.float32, device=spec_chunk.device)
        return pcm, buf.detach().clone(), primes

    @staticmethod
    def synthesis_flush(
        eos_specs: torch.Tensor,  # [B, 129, 3]
        ola_buf: torch.Tensor,
        emitted_primes: int,
    ) -> torch.Tensor:
        if emitted_primes == 0:
            return torch.empty((ola_buf.shape[0], 0), dtype=torch.float32, device=ola_buf.device)
        win = periodic_hann_window(256, device=eos_specs.device, dtype=torch.float32)
        td = torch.fft.irfft(eos_specs.transpose(1, 2), n=256, dim=-1) * (win / CausalHannSTFT256Hop64.WIN_SQ_SUM)[None, None, :]
        buf = ola_buf.clone()
        primes = emitted_primes
        outs = []
        for i in range(3):
            cur = torch.cat([buf + td[:, i, :192], td[:, i, 192:256]], dim=-1)
            if primes >= 3:
                outs.append(cur[:, :64])
            else:
                primes += 1
            buf = cur[:, 64:]
        return torch.cat(outs, dim=-1) if outs else torch.empty((ola_buf.shape[0], 0), dtype=torch.float32, device=ola_buf.device)


class CausalHannSTFT512Hop128:
    """Exact trailing-hop `n_fft=512, hop=128` (75% overlap!) periodic-Hann causal STFT + StreamingOLA (2 subframes/mel).

    Eliminates 50%-overlap circular STFT time-aliasing AND 64-sample rectangular sub-frame staircases while
    preserving full `512`-pt (`43 Hz`) harmonic frequency resolution and `5.8 ms` transient resolution!
    Exact 384-sample (`1.5` mel frame = `17.4 ms`) OLA lag (still half of Vocos v4's `734`-sample lag)
    and `<= 1e-6` identity & chunk-streaming parity.
    """

    N_FFT = 512
    HOP = 128
    N_BINS = 257
    WIN_SQ_SUM = 1.5

    @staticmethod
    def analysis_full(x: torch.Tensor) -> torch.Tensor:
        """`[B, S*128] -> [B, 257, S]` complex64."""
        B, L = x.shape
        assert L % 128 == 0
        S = L // 128
        if S == 0:
            return torch.empty((B, 257, 0), dtype=torch.complex64, device=x.device)
        win = periodic_hann_window(512, device=x.device, dtype=torch.float32)
        x_pad = F.pad(x.float(), (384, 0))
        frames = x_pad.unfold(-1, 512, 128) * win[None, None, :]
        return torch.fft.rfft(frames, n=512, dim=-1).transpose(1, 2)

    @staticmethod
    def synthesis_full(spec: torch.Tensor, eos_specs: torch.Tensor | None = None) -> torch.Tensor:
        """`spec [B, 257, S]` (+ optional `eos_specs [B, 257, 3]`) -> `[B, S*128]`."""
        B, F_bins, S = spec.shape
        assert F_bins == 257
        if S == 0:
            return torch.empty((B, 0), dtype=torch.float32, device=spec.device)
        win = periodic_hann_window(512, device=spec.device, dtype=torch.float32)
        eos = torch.zeros((B, 257, 3), dtype=spec.dtype, device=spec.device) if eos_specs is None else eos_specs
        all_spec = torch.cat([spec, eos], dim=-1)  # [B, 257, S+3]
        td = torch.fft.irfft(all_spec.transpose(1, 2), n=512, dim=-1) * (win / CausalHannSTFT512Hop128.WIN_SQ_SUM)[None, None, :]
        out = (
            td[:, 0:S, 384:512]
            + td[:, 1 : S + 1, 256:384]
            + td[:, 2 : S + 2, 128:256]
            + td[:, 3 : S + 3, 0:128]
        )
        return out.reshape(B, S * 128)

    @staticmethod
    def analysis_step(x_chunk: torch.Tensor, prev_tail: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`x_chunk [B, C*128]`, `prev_tail [B, 384]` -> `spec [B, 257, C]`, `next_tail [B, 384]`."""
        B, L = x_chunk.shape
        assert L % 128 == 0
        C = L // 128
        if C == 0:
            return torch.empty((B, 257, 0), dtype=torch.complex64, device=x_chunk.device), prev_tail
        win = periodic_hann_window(512, device=x_chunk.device, dtype=torch.float32)
        cat = torch.cat([prev_tail, x_chunk.float()], dim=-1)
        frames = cat.unfold(-1, 512, 128) * win[None, None, :]
        spec = torch.fft.rfft(frames, n=512, dim=-1).transpose(1, 2)
        return spec, cat[:, -384:].detach().clone()

    @staticmethod
    def synthesis_step(
        spec_chunk: torch.Tensor,
        ola_buf: torch.Tensor,  # [B, 384]
        emitted_primes: int,    # 0..3
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        B, F_bins, C = spec_chunk.shape
        assert F_bins == 257
        if C == 0:
            return torch.empty((B, 0), dtype=torch.float32, device=spec_chunk.device), ola_buf, emitted_primes
        win = periodic_hann_window(512, device=spec_chunk.device, dtype=torch.float32)
        td = torch.fft.irfft(spec_chunk.transpose(1, 2), n=512, dim=-1) * (win / CausalHannSTFT512Hop128.WIN_SQ_SUM)[None, None, :]
        buf = ola_buf.clone()
        primes = emitted_primes
        outs = []
        for i in range(C):
            cur = torch.cat([buf + td[:, i, :384], td[:, i, 384:512]], dim=-1)
            if primes >= 3:
                outs.append(cur[:, :128])
            else:
                primes += 1
            buf = cur[:, 128:]
        pcm = torch.cat(outs, dim=-1) if outs else torch.empty((B, 0), dtype=torch.float32, device=spec_chunk.device)
        return pcm, buf.detach().clone(), primes

    @staticmethod
    def synthesis_flush(
        eos_specs: torch.Tensor,  # [B, 257, 3]
        ola_buf: torch.Tensor,
        emitted_primes: int,
    ) -> torch.Tensor:
        if emitted_primes == 0:
            return torch.empty((ola_buf.shape[0], 0), dtype=torch.float32, device=ola_buf.device)
        win = periodic_hann_window(512, device=eos_specs.device, dtype=torch.float32)
        td = torch.fft.irfft(eos_specs.transpose(1, 2), n=512, dim=-1) * (win / CausalHannSTFT512Hop128.WIN_SQ_SUM)[None, None, :]
        buf = ola_buf.clone()
        primes = emitted_primes
        outs = []
        for i in range(3):
            cur = torch.cat([buf + td[:, i, :384], td[:, i, 384:512]], dim=-1)
            if primes >= 3:
                outs.append(cur[:, :128])
            else:
                primes += 1
            buf = cur[:, 128:]
        return torch.cat(outs, dim=-1) if outs else torch.empty((ola_buf.shape[0], 0), dtype=torch.float32, device=ola_buf.device)
