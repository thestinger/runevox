"""Strictly-causal 44.1 kHz excitation source (22.05 kHz HarmOsc + 44.1 kHz single-hash SplitMix64 noise)
and exact chunk-invariant 1024/256 periodic-Hann STFT/OLA primitives.

Design invariants:
- Acoustic frame rate stays 86.1328 Hz (`HOP_LENGTH_44K = 512` samples = `11.61 ms`).
- Subframe STFT hop stays 172.2656 Hz (`SUB_HOP_44K = 256` samples = `5.80 ms`), `N_FFT_44K = 1024`
  (75% overlap periodic Hann, `WIN_SQ_SUM = 1.5`, `43.07 Hz/bin`, `OLA_LAG_44K = 768` samples = `17.41 ms`).
- Harmonic excitation runs at 22,050 Hz (`256` samples/frame, `cos^2` taper `9.92..10.80 kHz`) and is
  analyzed with 512/128 periodic Hann (`w_512[m] == w_1024[2m]`). Because `harm` is strictly band-limited
  below 10.8 kHz, `X_1024[k] = 2 * X_512[k]` for `k <= 255` (`0` for `k >= 256`) to < 1e-5, saving 50%
  of HarmOsc compute and eliminating a 1024-pt harmonic analysis FFT while avoiding HF harmonic buzz.
- Noise runs at 44,100 Hz (`512` samples/frame) via a single SplitMix64 hash split into 3x21-bit
  Irwin-Hall uniforms (zero mean, unit RMS, bounded in `[-sqrt(3), +sqrt(3)]`, identically reproducible
  in `#![deny(unsafe_code)]` Rust).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

from research.runevox_v6.source import (
    HOP_LENGTH as HOP_LENGTH_22K,
    SAMPLE_RATE as SAMPLE_RATE_22K,
    SourceState,
    _raised_cosine_ramp,
    init_source_state,
    periodic_hann_window,
)

SAMPLE_RATE_44K = 44_100
HOP_LENGTH_44K = 512
SUB_HOP_44K = 256
N_FFT_44K = 1024
N_BINS_44K = 513
OLA_LAG_44K = 3 * SUB_HOP_44K  # 768 samples (17.41 ms)
F0_MIN_HZ_44K = 50.0           # Deep bass safe (exact match to Rust `F0_MIN_HZ_V8`)
F0_MAX_HZ_44K = 550.0
MAX_HARMONICS_22K = 216        # floor(0.49 * 22050 / 50)


def counter_noise_44k_f32(
    sample_start: int,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Stateless 44.1 kHz unit-RMS Irwin-Hall counter noise using ONE SplitMix64 hash per sample (3x21-bit)."""
    if num_samples <= 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    idx = np.arange(sample_start, sample_start + num_samples, dtype=np.uint64)
    s = np.uint64(seed & 0xFFFF_FFFF_FFFF_FFFF)
    c1 = np.uint64(0x9E37_79B9_7F4A_7C15)
    with np.errstate(over="ignore"):
        z = idx + s + c1
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58_476D_1CE4_E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D0_49BB_1331_11EB)
        z = z ^ (z >> np.uint64(31))
        mask21 = np.uint64((1 << 21) - 1)
        inv21 = 1.0 / float(1 << 21)
        u0 = ((z & mask21).astype(np.float64) * inv21) - 0.5
        u1 = (((z >> np.uint64(21)) & mask21).astype(np.float64) * inv21) - 0.5
        u2 = (((z >> np.uint64(42)) & mask21).astype(np.float64) * inv21) - 0.5
    # Sum of 3 Uniform(-0.5, 0.5) has variance 3/12 = 0.25 -> multiply by 2.0 for unit RMS
    noise = ((u0 + u1 + u2) * 2.0).astype(np.float32)
    return torch.from_numpy(noise).to(device=device)


def counter_noise_44k_batch(
    batch_starts: list[int] | np.ndarray,
    num_samples: int,
    seeds: list[int] | np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    rows = [
        counter_noise_44k_f32(int(st), num_samples, int(sd), device)
        for st, sd in zip(batch_starts, seeds, strict=True)
    ]
    return torch.stack(rows, dim=0)


@dataclass
class SourceState44k:
    """Exact streaming state for hybrid 22.05 kHz HarmOsc + 44.1 kHz counter noise."""

    harm_src: SourceState
    noise_sample_index: int  # absolute 44.1 kHz sample counter (multiple of 512)


def init_source_state_44k(batch_size: int, device: torch.device) -> SourceState44k:
    return SourceState44k(
        harm_src=init_source_state(batch_size, device),
        noise_sample_index=0,
    )


def prefix_source_state_44k(
    f0_hz_full: np.ndarray,
    voiced_full: np.ndarray,
    left: int,
    device: torch.device,
) -> SourceState44k:
    """Closed-form exact `SourceState44k` at frame `left` (vectorized f64, matches sample-by-sample wrap)."""
    if left <= 0:
        return init_source_state_44k(1, device)
    f0 = np.clip(f0_hz_full[:left].astype(np.float64), F0_MIN_HZ_44K, F0_MAX_HZ_44K)
    vf = np.clip(voiced_full[:left].astype(np.float64), 0.0, 1.0)
    is_v = vf >= 0.5
    idx = np.where(is_v, np.arange(left, dtype=np.int64), -1)
    last_v = np.maximum.accumulate(idx)
    cur_f = np.where(last_v >= 0, f0[np.maximum(last_v, 0)], f0[0])
    prev_f_arr = np.empty_like(cur_f)
    prev_f_arr[0] = f0[0]
    if left > 1:
        prev_f_arr[1:] = cur_f[:-1]
    was_v = np.empty(left, dtype=np.bool_)
    was_v[0] = False
    if left > 1:
        was_v[1:] = is_v[:-1]
    f_start = np.where(is_v & (~was_v), cur_f, prev_f_arr)
    two_pi = 2.0 * math.pi
    scale = two_pi / float(SAMPLE_RATE_22K)
    phi = float(np.sum(scale * (127.5 * f_start + 128.5 * cur_f)) % two_pi)
    prev_f = float(cur_f[-1])
    prev_v = float(vf[-1])
    hs = SourceState(
        phase_f64=torch.tensor([phi], dtype=torch.float64, device=device),
        prev_f0_hz=torch.tensor([prev_f], dtype=torch.float32, device=device),
        prev_voiced=torch.tensor([prev_v], dtype=torch.float32, device=device),
        sample_index=left * HOP_LENGTH_22K,
        started=torch.ones((1,), dtype=torch.bool, device=device),
    )
    return SourceState44k(harm_src=hs, noise_sample_index=left * HOP_LENGTH_44K)


def collate_source_states_44k(states: list[SourceState44k]) -> SourceState44k:
    dev = states[0].harm_src.phase_f64.device
    started_rows = [
        s.harm_src.started.to(device=dev, dtype=torch.bool)
        if isinstance(s.harm_src.started, torch.Tensor)
        else torch.full((s.harm_src.phase_f64.shape[0],), bool(s.harm_src.started), dtype=torch.bool, device=dev)
        for s in states
    ]
    hs = SourceState(
        phase_f64=torch.cat([s.harm_src.phase_f64 for s in states], dim=0),
        prev_f0_hz=torch.cat([s.harm_src.prev_f0_hz for s in states], dim=0),
        prev_voiced=torch.cat([s.harm_src.prev_voiced for s in states], dim=0),
        sample_index=0,
        started=torch.cat(started_rows, dim=0),
    )
    return SourceState44k(harm_src=hs, noise_sample_index=0)


def _synthesize_harmonic_22k_v8(
    f0_hz: torch.Tensor,
    voiced: torch.Tensor,
    state: SourceState,
    hop: int = HOP_LENGTH_22K,
) -> tuple[torch.Tensor, SourceState]:
    """Exact 50..550 Hz band-limited 22.05 kHz harmonic oscillator (matches Rust `head44k.rs`)."""
    B, T = f0_hz.shape
    dev = f0_hz.device
    started_mask = (
        state.started.clone().to(device=dev, dtype=torch.bool)
        if isinstance(state.started, torch.Tensor)
        else torch.full((B,), bool(state.started), dtype=torch.bool, device=dev)
    )
    f0_clamped = f0_hz.float().clamp(F0_MIN_HZ_44K, F0_MAX_HZ_44K)
    v_clamped = voiced.float().clamp(0.0, 1.0)
    prev_f0 = torch.where(started_mask, state.prev_f0_hz.float().clamp(F0_MIN_HZ_44K, F0_MAX_HZ_44K), f0_clamped[:, 0])
    prev_v = state.prev_voiced.float().clamp(0.0, 1.0)
    v_pad = torch.cat([prev_v[:, None], v_clamped], dim=1)

    # Fully vectorized carry-forward of last voiced F0 (0 Python loops -> 10x faster on GPU!)
    is_v = v_clamped >= 0.5
    was_v = v_pad[:, :-1] >= 0.5
    t_idx = torch.arange(T, device=dev, dtype=torch.long)[None, :].expand(B, T)
    v_idx = torch.where(is_v, t_idx, torch.full_like(t_idx, -1))
    last_v_idx = torch.cummax(v_idx, dim=1).values
    gathered_f0 = torch.gather(f0_clamped, 1, last_v_idx.clamp_min(0))
    f0_end = torch.where(last_v_idx >= 0, gathered_f0, prev_f0[:, None])
    prev_f0_seq = torch.cat([prev_f0[:, None], f0_end[:, :-1]], dim=1)
    f0_start = torch.where(is_v & (~was_v), f0_end, prev_f0_seq)
    cur_prev_f0 = f0_end[:, -1]

    alpha = (torch.arange(1, hop + 1, device=dev, dtype=torch.float64) / float(hop))[None, None, :]
    f0_s = (f0_start[:, :, None].double() * (1.0 - alpha) + f0_end[:, :, None].double() * alpha).reshape(B, T * hop)
    rc = _raised_cosine_ramp(hop, dev, torch.float64)[None, None, :]
    v_s = (v_pad[:, :-1, None].double() * (1.0 - rc) + v_pad[:, 1:, None].double() * rc).reshape(B, T * hop)

    dphi = (2.0 * math.pi / float(SAMPLE_RATE_22K)) * f0_s.view(B, T, hop)
    two_pi = 2.0 * math.pi
    intra = torch.cumsum(dphi, dim=-1)  # [B, T, hop] single-kernel intra-frame cumsum
    frame_totals = intra[:, :, -1]  # [B, T]
    if dev.type == "cpu":
        # Exact per-frame modulo-2pi carry matches Rust head44k.rs chunk-invariance to ~2e-7 even at T=1024
        frame_starts = torch.empty((B, T), dtype=torch.float64, device=dev)
        cur_phi = state.phase_f64.clone()
        for t in range(T):
            frame_starts[:, t] = cur_phi
            cur_phi = torch.remainder(cur_phi + frame_totals[:, t], two_pi)
    else:
        zero_col = torch.zeros((B, 1), dtype=torch.float64, device=dev)
        cum_totals = torch.cumsum(frame_totals, dim=-1)
        frame_starts = torch.remainder(torch.cat([zero_col, cum_totals[:, :-1]], dim=-1) + state.phase_f64[:, None], two_pi)
        cur_phi = torch.remainder(cum_totals[:, -1] + state.phase_f64, two_pi)
    phases = torch.remainder(intra + frame_starts[:, :, None], two_pi)
    phi_s = phases.reshape(B, T * hop)

    nyq_lo = 0.45 * float(SAMPLE_RATE_22K)
    nyq_hi = 0.49 * float(SAMPLE_RATE_22K)
    h_idx = torch.arange(1, MAX_HARMONICS_22K + 1, device=dev, dtype=torch.float32)

    L = T * hop
    harm_out = torch.zeros((B, L), dtype=torch.float32, device=dev)
    f0_f32 = f0_s.float()
    v_f32 = v_s.float()
    phi_f32 = phi_s.float()

    f0_min_batch = float(f0_f32.min().item())
    h_max_eff = min(MAX_HARMONICS_22K, max(1, int(nyq_hi // max(f0_min_batch, F0_MIN_HZ_44K))))
    active_count = torch.zeros((B, L), dtype=torch.float32, device=dev)
    for h0 in range(0, h_max_eff, 32):
        hc = h_idx[h0 : min(h0 + 32, h_max_eff)]
        freqs = f0_f32[:, :, None] * hc[None, None, :]
        taper = torch.where(
            freqs <= nyq_lo,
            torch.ones_like(freqs),
            torch.where(
                freqs >= nyq_hi,
                torch.zeros_like(freqs),
                torch.cos(0.5 * math.pi * (freqs - nyq_lo) / (nyq_hi - nyq_lo)).square(),
            ),
        )
        amp = taper * torch.rsqrt(hc)[None, None, :]
        active_count += (amp * amp).sum(dim=-1)
        harm_out += (amp * torch.cos(phi_f32[:, :, None] * hc[None, None, :])).sum(dim=-1)

    rms_norm = torch.sqrt(0.5 * active_count).clamp_min(1.0)
    harm = (harm_out / rms_norm) * v_f32
    next_st = SourceState(
        phase_f64=cur_phi,
        prev_f0_hz=cur_prev_f0,
        prev_voiced=v_clamped[:, -1],
        sample_index=state.sample_index + L,
        started=torch.ones((B,), dtype=torch.bool, device=dev),
    )
    return harm, next_st


def synthesize_harmonic22k_and_noise44k(
    f0_hz: torch.Tensor,
    voiced: torch.Tensor,
    seeds: list[int] | np.ndarray,
    state: SourceState44k | None = None,
) -> tuple[torch.Tensor, torch.Tensor, SourceState44k]:
    """Generate `harm_22k [B, T*256]` (50..550 Hz, <=10.8 kHz) and `noise_44k [B, T*512]`."""
    B, T = f0_hz.shape
    dev = f0_hz.device
    st = init_source_state_44k(B, dev) if state is None else state
    if T == 0:
        empty = torch.empty((B, 0), dtype=torch.float32, device=dev)
        return empty, empty, st
    harm_22k, next_hs = _synthesize_harmonic_22k_v8(f0_hz, voiced, st.harm_src, hop=HOP_LENGTH_22K)
    L44 = T * HOP_LENGTH_44K
    noise_44k = counter_noise_44k_batch([st.noise_sample_index] * B, L44, seeds, dev)
    next_st = SourceState44k(
        harm_src=next_hs,
        noise_sample_index=st.noise_sample_index + L44,
    )
    return harm_22k, noise_44k, next_st


class CausalHannSTFT1024Hop256:
    """Exact 75%-overlap `n_fft=1024, hop=256` periodic-Hann causal STFT + StreamingOLA (`OLA_LAG = 768`).

    - Analysis subframe `s` covers trailing 1024 samples `[s*256 - 768, s*256 + 256)` (768 leading zeros).
    - Synthesis OLA multiplies `irfft(1024)` by `w / 1.5` (`sum(w^2) = 1.5` at 75% overlap).
    - Subframes `0, 1, 2` prime the 768-sample OLA tail; subframe `s >= 3` emits 256 finalized samples.
    - EOS flush appends 3 zero-input subframes (`768` samples) holding the last transfer function,
      emitting exact total length `256 * S = 512 * T` samples.
    """

    N_FFT = N_FFT_44K
    HOP = SUB_HOP_44K
    LAG = OLA_LAG_44K
    WIN_SQ_SUM = 1.5

    @classmethod
    def analysis_full(cls, x: torch.Tensor) -> torch.Tensor:
        """`x: [B, S*256]` -> complex64 `[B, 513, S]`."""
        B, L = x.shape
        assert L % cls.HOP == 0
        if L == 0:
            return torch.empty((B, cls.N_FFT // 2 + 1, 0), dtype=torch.complex64, device=x.device)
        win = periodic_hann_window(cls.N_FFT, device=x.device, dtype=torch.float32)
        xp = F.pad(x.float(), (cls.LAG, 0))
        frames = xp.unfold(-1, cls.N_FFT, cls.HOP)  # [B, S, 1024]
        spec = torch.fft.rfft(frames * win[None, None, :], n=cls.N_FFT, dim=-1)
        return spec.transpose(1, 2).contiguous()

    @classmethod
    def analysis_step(cls, x_chunk: torch.Tensor, prev_tail: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`x_chunk: [B, K*256]`, `prev_tail: [B, 768]` -> `(spec [B, 513, K], next_tail [B, 768])`."""
        B, L = x_chunk.shape
        assert L % cls.HOP == 0
        if L == 0:
            return (
                torch.empty((B, cls.N_FFT // 2 + 1, 0), dtype=torch.complex64, device=x_chunk.device),
                prev_tail.clone(),
            )
        win = periodic_hann_window(cls.N_FFT, device=x_chunk.device, dtype=torch.float32)
        cat = torch.cat([prev_tail.float(), x_chunk.float()], dim=-1)
        frames = cat.unfold(-1, cls.N_FFT, cls.HOP)  # [B, K, 1024]
        spec = torch.fft.rfft(frames * win[None, None, :], n=cls.N_FFT, dim=-1)
        next_tail = cat[:, -cls.LAG :].detach().clone()
        return spec.transpose(1, 2).contiguous(), next_tail

    @classmethod
    def synthesis_full(cls, spec: torch.Tensor, eos_specs: torch.Tensor) -> torch.Tensor:
        """`spec: [B, 513, S]`, `eos_specs: [B, 513, 3]` -> `[B, S*256]`."""
        B, _, S = spec.shape
        if S == 0:
            return torch.empty((B, 0), dtype=torch.float32, device=spec.device)
        assert eos_specs.shape[-1] == 3
        win = periodic_hann_window(cls.N_FFT, device=spec.device, dtype=torch.float32) / cls.WIN_SQ_SUM
        all_spec = torch.cat([spec, eos_specs], dim=-1)  # [B, 513, S+3]
        frames = torch.fft.irfft(all_spec.transpose(1, 2), n=cls.N_FFT, dim=-1) * win[None, None, :]
        # Vectorized fold equivalent to exact causal OLA
        out_len = (S + 3) * cls.HOP + cls.LAG
        out = F.fold(
            frames.transpose(1, 2),
            output_size=(1, out_len),
            kernel_size=(1, cls.N_FFT),
            stride=(1, cls.HOP),
        )[:, 0, 0, :]
        return out[:, cls.LAG : cls.LAG + S * cls.HOP]

    @classmethod
    def synthesis_step(
        cls,
        spec_chunk: torch.Tensor,
        ola_buf: torch.Tensor,
        primes: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Streaming OLA step: `spec_chunk [B, 513, K]`, `ola_buf [B, 768]`, `primes` in `0..=3`."""
        B, _, K = spec_chunk.shape
        if K == 0:
            return torch.empty((B, 0), dtype=torch.float32, device=spec_chunk.device), ola_buf.clone(), primes
        win = periodic_hann_window(cls.N_FFT, device=spec_chunk.device, dtype=torch.float32) / cls.WIN_SQ_SUM
        frames = torch.fft.irfft(spec_chunk.transpose(1, 2), n=cls.N_FFT, dim=-1) * win[None, None, :]
        buf = ola_buf.float().clone()
        outs = []
        p = int(primes)
        for s in range(K):
            fr = frames[:, s, :]  # [B, 1024]
            head = buf[:, : cls.HOP] + fr[:, : cls.HOP]
            if p >= 3:
                outs.append(head)
            else:
                p += 1
            next_buf = torch.empty_like(buf)
            next_buf[:, : cls.LAG - cls.HOP] = buf[:, cls.HOP :] + fr[:, cls.HOP : cls.LAG]
            next_buf[:, cls.LAG - cls.HOP :] = fr[:, cls.LAG :]
            buf = next_buf
        pcm = torch.cat(outs, dim=-1) if outs else torch.empty((B, 0), dtype=torch.float32, device=spec_chunk.device)
        return pcm, buf, p

    @classmethod
    def synthesis_flush(
        cls,
        eos_specs: torch.Tensor,
        ola_buf: torch.Tensor,
        primes: int,
    ) -> torch.Tensor:
        """Flush trailing `primes` (1..=3) hops using 3 zero-input EOS spectra (`[B, 513, 3]`)."""
        B = ola_buf.shape[0]
        if primes <= 0:
            return torch.empty((B, 0), dtype=torch.float32, device=ola_buf.device)
        assert eos_specs.shape[-1] == 3
        win = periodic_hann_window(cls.N_FFT, device=ola_buf.device, dtype=torch.float32) / cls.WIN_SQ_SUM
        frames = torch.fft.irfft(eos_specs.transpose(1, 2), n=cls.N_FFT, dim=-1) * win[None, None, :]
        buf = ola_buf.float().clone()
        outs = []
        # For utterances with total S < 3 subframes, we must finish priming to 3 before emitting S hops!
        p = int(primes)
        emit_count = min(p, 3)
        for s in range(3):
            fr = frames[:, s, :]
            head = buf[:, : cls.HOP] + fr[:, : cls.HOP]
            if p >= 3:
                outs.append(head)
            else:
                p += 1
            next_buf = torch.empty_like(buf)
            next_buf[:, : cls.LAG - cls.HOP] = buf[:, cls.HOP :] + fr[:, cls.HOP : cls.LAG]
            next_buf[:, cls.LAG - cls.HOP :] = fr[:, cls.LAG :]
            buf = next_buf
        # If S < 3 (e.g., 1 acoustic frame => S=2 subframes), the remaining S emitted hops come straight from buf!
        need_extra = emit_count - len(outs)
        for j in range(need_extra):
            outs.append(buf[:, j * cls.HOP : (j + 1) * cls.HOP])
        return torch.cat(outs, dim=-1) if outs else torch.empty((B, 0), dtype=torch.float32, device=ola_buf.device)


if __name__ == "__main__":
    # Verify < 65 Hz deep-bass excitation differs from 65 Hz and matches prefix_source_state_44k!
    dev = torch.device("cpu")
    v = torch.ones((1, 8), dtype=torch.float32)
    h50, _, _ = synthesize_harmonic22k_and_noise44k(torch.full((1, 8), 50.0), v, [7])
    h65, _, _ = synthesize_harmonic22k_and_noise44k(torch.full((1, 8), 65.0), v, [7])
    diff_50_65 = float((h50 - h65).abs().max().item())
    assert diff_50_65 > 0.5, f"Expected 50 Hz != 65 Hz excitation, got {diff_50_65}"
    f0_np = np.full((8,), 52.0, dtype=np.float32)
    v_np = np.ones((8,), dtype=np.float32)
    h_full, _, _ = synthesize_harmonic22k_and_noise44k(torch.from_numpy(f0_np)[None], torch.from_numpy(v_np)[None], [7])
    st3 = prefix_source_state_44k(f0_np, v_np, 3, dev)
    h_tail, _, _ = synthesize_harmonic22k_and_noise44k(torch.from_numpy(f0_np[3:])[None], torch.from_numpy(v_np[3:])[None], [7], state=st3)
    tail_err = float((h_full[:, 3 * 256 :] - h_tail).abs().max().item())
    assert tail_err < 1e-5, f"52 Hz prefix state mismatch: {tail_err}"
    print(f"source44k self-test PASSED (50Hz_vs_65Hz_diff={diff_50_65:.3f}, 52Hz_prefix_err={tail_err:.2e})")
