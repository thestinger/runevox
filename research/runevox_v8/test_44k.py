"""Gate unit tests for RuneVox v8 native 44.1 kHz excitation, 1024/256 OLA, and both head arms."""
from __future__ import annotations

import math
import torch

from research.runevox_v6.source import CausalHannSTFT512Hop128
from research.runevox_v8.heads44k import H1024Full513SlimHead, H1024Knot289Head
from research.runevox_v8.source44k import (
    CausalHannSTFT1024Hop256,
    HOP_LENGTH_44K,
    SAMPLE_RATE_44K,
    counter_noise_44k_f32,
    prefix_source_state_44k,
    synthesize_harmonic22k_and_noise44k,
)


def test_1024_256_ola_identity() -> None:
    torch.manual_seed(0)
    for n_frames in (1, 2, 5, 19):
        x = torch.randn((2, n_frames * HOP_LENGTH_44K), dtype=torch.float32)
        sp = CausalHannSTFT1024Hop256.analysis_full(x)
        zeros = torch.zeros((2, 768), dtype=torch.float32)
        tail = torch.nn.functional.pad(x, (768, 0))[:, -768:]
        eos, _ = CausalHannSTFT1024Hop256.analysis_step(zeros, tail)
        y = CausalHannSTFT1024Hop256.synthesis_full(sp, eos)
        err = float((x - y).abs().max().item())
        assert y.shape == x.shape, f"shape mismatch {y.shape} vs {x.shape}"
        assert err <= 1e-6, f"OLA identity error too high for T={n_frames}: {err:.3e}"
    print("[PASS] 1024/256 OLA identity <= 1e-6 (T=1,2,5,19)")


def test_single_hash_noise_stats_and_chunk_invariance() -> None:
    full = counter_noise_44k_f32(0, 44100, 12345, torch.device("cpu"))
    c1 = counter_noise_44k_f32(0, 12345, 12345, torch.device("cpu"))
    c2 = counter_noise_44k_f32(12345, 44100 - 12345, 12345, torch.device("cpu"))
    assert torch.equal(full, torch.cat([c1, c2])), "counter noise not bit-exact across splits"
    mean = float(full.mean().item())
    rms = float(full.square().mean().sqrt().item())
    assert abs(mean) < 0.02 and abs(rms - 1.0) < 0.02, f"noise mean={mean:.4f}, rms={rms:.4f}"
    print(f"[PASS] single-hash SplitMix64 noise bit-exact (mean={mean:+.4f}, rms={rms:.4f})")


def test_harmonic_22k_to_44k_spectral_equivalence() -> None:
    # Band-limited 22.05 kHz harmonic signal upsampled via exact zero-padded FFT must match 2 * X_512[0..255]
    T = 12
    f0 = torch.linspace(110.0, 260.0, T)[None]
    v = torch.ones((1, T))
    harm_22k, _, _ = synthesize_harmonic22k_and_noise44k(f0, v, [7])
    # Exact band-limited 2x upsample via global rfft/irfft
    H22 = torch.fft.rfft(harm_22k, dim=-1)
    H44 = torch.zeros((1, harm_22k.shape[-1] + 1), dtype=H22.dtype)
    H44[:, : H22.shape[-1]] = H22 * 2.0
    harm_44k = torch.fft.irfft(H44, n=harm_22k.shape[-1] * 2, dim=-1)

    p512 = CausalHannSTFT512Hop128.analysis_full(harm_22k)
    p1024 = CausalHannSTFT1024Hop256.analysis_full(harm_44k)
    # Compare interior subframes (avoid global circular edge) on bins 0..255
    diff = (p1024[:, :256, 4:-4] - 2.0 * p512[:, :256, 4:-4]).abs().max().item()
    ref = p1024[:, :256, 4:-4].abs().max().item()
    rel_db = 20.0 * math.log10(max(diff, 1e-12) / max(ref, 1e-12))
    assert rel_db < -60.0, f"22k->44k harmonic STFT mismatch: {rel_db:.1f} dB"
    print(f"[PASS] 22k->44k harmonic spectrum exactness: {rel_db:.1f} dB (max diff={diff:.2e})")


def test_heads_chunk_invariance_and_budget() -> None:
    torch.manual_seed(42)
    for name, cls in (("H1024Knot289", H1024Knot289Head), ("H1024Full513Slim", H1024Full513SlimHead)):
        head = cls(in_dim=256).eval()
        n_params = sum(p.numel() for p in head.parameters())
        macs = head.learned_macs_per_frame()
        for T, sched in ((1, [1]), (2, [1, 1]), (15, [1] * 15), (15, [2, 3, 1, 5, 4]), (15, [7, 8])):
            z = torch.randn((1, 256, T)) * 0.5
            f0 = torch.linspace(95.0, 220.0, T)[None]
            v = torch.tensor([[1.0 if (i % 5 != 2) else 0.0 for i in range(T)]])
            with torch.no_grad():
                y_full = head(z, f0, v, [99])
                st = head.init_state(1, torch.device("cpu"))
                chunks = []
                pos = 0
                for step in sched:
                    c, st = head.stream_step(z[:, :, pos : pos + step], f0[:, pos : pos + step], v[:, pos : pos + step], [99], st)
                    chunks.append(c)
                    pos += step
                chunks.append(head.stream_flush(st))
                y_stream = torch.cat(chunks, dim=-1)
            assert y_full.shape == (1, 1, T * HOP_LENGTH_44K), f"{name} bad full shape {y_full.shape}"
            assert y_stream.shape == y_full.shape, f"{name} bad stream shape {y_stream.shape} vs {y_full.shape}"
            err = float((y_full - y_stream).abs().max().item())
            assert err <= 1e-5, f"{name} T={T} sched={sched} chunk diff={err:.3e}"
        print(f"[PASS] {name:16s} | params={n_params:,} | MACs/frame={macs/1e6:.2f}M | chunk invariance <= 1e-5 (incl. T=1,2,15)")


if __name__ == "__main__":
    test_1024_256_ola_identity()
    test_single_hash_noise_stats_and_chunk_invariance()
    test_harmonic_22k_to_44k_spectral_equivalence()
    test_heads_chunk_invariance_and_budget()
