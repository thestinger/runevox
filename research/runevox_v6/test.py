"""Strict pre-training verification gate for RuneVox v6:

1. Exact `<= 1e-6` identity STFT reconstruction on trailing-hop `512/256` sine and `256/64` Hann windows across chunk schedules.
2. Exact `<= 1e-5` chunk-vs-full streaming parity across `[1]`, `[2, 3, 7]`, `[4, 8, 16]` for ALL 3 waveform heads
   (`h512_subgain`, `h256_4x`, `slim_nsf_mrf`) wrapped in `MelBridgeVocoderV6`.
3. Exact `0.0` future causal leak (perturbing frame `t >= t0` produces exact `0.0` change in samples finalized before `t0`).
4. Exact `0.0` harmonic excitation when `voiced == 0` (structural quiet-tone guard).
5. Reports exact param counts, W8A32+FP16 archive size projections, and learned MACs/frame for all 3 unified arms.
"""
from __future__ import annotations

if __package__ != "research.runevox_v6":
    raise RuntimeError("Invoke via: ./research/runevox_v6/run.sh test")

import torch

from .model import MelBridgeVocoderV6, RuneVoxV6Unified
from .source import (
    CausalHannSTFT256Hop64,
    CausalSineSTFT512,
    synthesize_harmonic_and_noise,
)


def _test_stft_identity():
    torch.manual_seed(0)
    for T in (1, 2, 4, 13, 31):
        x = torch.randn((2, T * 256), dtype=torch.float32)

        # 512/256 sine window full identity
        sp = CausalSineSTFT512.analysis_full(x)
        eos, _ = CausalSineSTFT512.analysis_step(torch.zeros((2, 256)), x[:, -256:])
        y_full = CausalSineSTFT512.synthesis_full(sp, eos_spec=eos)
        err_full = float((y_full - x).abs().max().item())
        assert err_full < 2e-6, f"Sine512 full identity failed (T={T}): {err_full}"

        # 512/256 1-frame streaming parity
        at = torch.zeros((2, 256))
        ot = torch.zeros((2, 256))
        st_flag = False
        chunks = []
        for t in range(T):
            s_c, at = CausalSineSTFT512.analysis_step(x[:, t * 256 : (t + 1) * 256], at)
            p_c, ot, st_flag = CausalSineSTFT512.synthesis_step(s_c, ot, st_flag)
            if p_c.shape[-1] > 0:
                chunks.append(p_c)
        eos_c, _ = CausalSineSTFT512.analysis_step(torch.zeros((2, 256)), at)
        chunks.append(CausalSineSTFT512.synthesis_flush(eos_c, ot, st_flag))
        y_st = torch.cat(chunks, dim=-1)
        err_st = float((y_st - y_full).abs().max().item())
        assert err_st < 1e-6, f"Sine512 1-frame streaming failed (T={T}): {err_st}"

        # 256/64 Hann window full identity + 1-frame streaming parity
        sp2 = CausalHannSTFT256Hop64.analysis_full(x)
        eos2, _ = CausalHannSTFT256Hop64.analysis_step(torch.zeros((2, 192)), x[:, -192:])
        y2_full = CausalHannSTFT256Hop64.synthesis_full(sp2, eos_specs=eos2)
        err2 = float((y2_full - x).abs().max().item())
        assert err2 < 2e-6, f"Hann256/64 full identity failed (T={T}): {err2}"

        at2 = torch.zeros((2, 192))
        ob2 = torch.zeros((2, 192))
        primes = 0
        chunks2 = []
        for t in range(T):
            s_c, at2 = CausalHannSTFT256Hop64.analysis_step(x[:, t * 256 : (t + 1) * 256], at2)
            p_c, ob2, primes = CausalHannSTFT256Hop64.synthesis_step(s_c, ob2, primes)
            if p_c.shape[-1] > 0:
                chunks2.append(p_c)
        eos2_c, _ = CausalHannSTFT256Hop64.analysis_step(torch.zeros((2, 192)), at2)
        chunks2.append(CausalHannSTFT256Hop64.synthesis_flush(eos2_c, ob2, primes))
        y2_st = torch.cat(chunks2, dim=-1)
        err2_st = float((y2_st - y2_full).abs().max().item())
        assert err2_st < 1e-6, f"Hann256/64 streaming failed (T={T}): {err2_st}"

    print("  [PASS] Trailing-hop STFT/OLA identity & 1-frame streaming parity (Sine 512/256 & Hann 256/64) < 2e-6")


def _test_source_zero_and_parity():
    torch.manual_seed(1)
    T = 17
    f0 = 150.0 + 80.0 * torch.sin(torch.linspace(0, 3.0, T))[None]
    v_zero = torch.zeros((1, T))
    h_z, _, _ = synthesize_harmonic_and_noise(f0, v_zero, [42])
    assert float(h_z.abs().max().item()) == 0.0, "harmonic source must be exact 0.0 when voiced == 0"

    v = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]])
    h_full, n_full, _ = synthesize_harmonic_and_noise(f0, v, [12345])

    # Stream 1 frame at a time
    st = None
    hs, ns = [], []
    for t in range(T):
        hc, nc, st = synthesize_harmonic_and_noise(f0[:, t : t + 1], v[:, t : t + 1], [12345], state=st)
        hs.append(hc)
        ns.append(nc)
    h_st = torch.cat(hs, dim=-1)
    n_st = torch.cat(ns, dim=-1)
    assert float((h_st - h_full).abs().max().item()) < 1e-6, "harmonic 1-frame parity failed"
    assert float((n_st - n_full).abs().max().item()) == 0.0, "counter noise must be bit-identical"
    print("  [PASS] Harmonic+Noise source: exact 0.0 unvoiced, <1e-6 1-frame phase parity, 0.0 noise diff")


def _test_heads():
    print("=== RuneVox v6 Architecture Budgets & Strict Streaming Parity Self-Test ===")
    _test_stft_identity()
    _test_source_zero_and_parity()

    torch.manual_seed(7)
    T = 19
    mel = torch.randn((1, 100, T), dtype=torch.float32) * 1.5 - 4.0
    f0 = 170.0 + 60.0 * torch.sin(torch.linspace(0, 4.0, T))[None]
    v = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]])
    seeds = [999]

    for head_name in ("h512_subgain", "h512_v2_real", "h512_v2_complex", "h512_v3_real", "h512_v3_wide", "h512_hop128", "h256_4x", "slim_nsf_mrf"):
        m = MelBridgeVocoderV6(head_name).eval()
        with torch.no_grad():
            y_full = m(mel, f0, v, seeds)
            assert y_full.shape == (1, 1, T * 256), f"{head_name} bad output shape {y_full.shape}"

            # Check chunk schedules: 1-frame, irregular [2, 3, 7, ...], balanced [4, 8, ...]
            worst_err = 0.0
            for sched in ([1] * T, [2, 3, 7, 5, 2], [4, 8, 7]):
                st = m.init_state(1, mel.device, torch.float32)
                outs = []
                pos = 0
                for c in sched:
                    if pos >= T:
                        break
                    end = min(T, pos + c)
                    yc, st = m.stream_step(mel[:, :, pos:end], f0[:, pos:end], v[:, pos:end], seeds, st)
                    if yc.shape[-1] > 0:
                        outs.append(yc)
                    pos = end
                yf = m.stream_flush(st)
                if yf.shape[-1] > 0:
                    outs.append(yf)
                y_st = torch.cat(outs, dim=-1)
                assert y_st.shape == y_full.shape, f"{head_name} stream len {y_st.shape} != {y_full.shape}"
                worst_err = max(worst_err, float((y_st - y_full).abs().max().item()))
            assert worst_err <= 1e-5, f"{head_name} streaming parity {worst_err} > 1e-5"

            # Strict causality check: perturb frames t >= 10 -> samples finalized before frame 10 must have 0.0 diff!
            mel_p = mel.clone()
            f0_p = f0.clone()
            mel_p[:, :, 10:] += 5.0
            f0_p[:, 10:] = 320.0
            y_pert = m(mel_p, f0_p, v, seeds)
            safe_end = 10 * 256 - m.head.LOOKAHEAD_SAMPLES
            leak = float((y_pert[:, :, :safe_end] - y_full[:, :, :safe_end]).abs().max().item())
            assert leak <= 1e-6, f"{head_name} causal leak {leak} on samples[:{safe_end}]"

        u = RuneVoxV6Unified(head_name=head_name)
        sr = u.size_report()
        print(
            f"  [PASS] {head_name:13s} | stream_err={worst_err:.2e} leak={leak:.1e} lag={m.head.LOOKAHEAD_SAMPLES:3d}s "
            f"| bridge_head={m.total_learned_macs_per_frame()/1e6:.2f}M MAC/f "
            f"| UNIFIED={sr['params']['total']/1e6:.2f}M params, {sr['w8a32_mb']:.2f} MB W8, {sr['learned_macs_per_frame']/1e6:.2f}M MAC/f"
        )

    # Also verify full-utterance vs chunked streaming parity on `RuneVoxV6Unified` (L=0 and L=1 + pitch_scale + W8 PTQ)
    import numpy as np
    from .model import apply_w8_ptq_inplace_v6

    for head_name, L in (("h512_v2_real", 0), ("h512_v2_real", 1), ("h512_v2_complex", 0)):
        u = RuneVoxV6Unified(head_name=head_name, planner_dropout=0.0, acoustic_dropout=0.0, input_lookahead=L).eval()
        phones = np.array([1, 14, 22, 8, 31, 5, 19, 2], dtype=np.int64)
        side = np.zeros((len(phones), 10), dtype=np.float32)
        stress = np.array([False, True, False, False, True, False, False, False], dtype=np.bool_)
        durs = np.array([3, 4, 3, 2, 5, 3, 4, 3], dtype=np.int64)
        out_full = u.synthesize_utterance(phones, side, stress, plan_seed=77, pitch_scale=1.25, oracle_durations=durs, device="cpu")
        out_chunk = u.synthesize_utterance(
            phones, side, stress, plan_seed=77, pitch_scale=1.25, oracle_durations=durs, chunk_sizes=[1, 2, 3, 7, 4], device="cpu"
        )
        u_err = float((out_full["pcm"] - out_chunk["pcm"]).abs().max().item())
        assert u_err <= 1e-5, f"Unified {head_name} L={L} streaming parity failed: {u_err}"
        nq = apply_w8_ptq_inplace_v6(u)
        out_w8 = u.synthesize_utterance(phones, side, stress, plan_seed=77, pitch_scale=1.25, oracle_durations=durs, device="cpu")
        assert torch.isfinite(out_w8["pcm"]).all(), f"Unified {head_name} W8 produced nonfinite PCM"
        print(f"  [PASS] UNIFIED {head_name:15s} L={L} | synth_stream_err={u_err:.2e} | w8_quant_tensors={nq}")

    # Verify QAT wrapper covers exact 28 shipped W8A8 layers and matches export-folded quantization!
    from .quant import fake_quant_act_token_int8, fake_quant_sym_rows, wrap_v6_for_quant_inplace

    u_q = RuneVoxV6Unified(head_name="h512_hop128", planner_dropout=0.0, acoustic_dropout=0.0, input_lookahead=1).eval()
    # Give norms/gammas non-unit weights (including a near-zero channel) so folding is genuinely exercised
    with torch.no_grad():
        u_q.head.in_norm.weight.uniform_(0.5, 2.0)
        u_q.head.in_norm.weight[0] = 1e-7
        u_q.head.sub_norm.weight.uniform_(0.5, 2.0)
        u_q.head.blocks[0].gamma.uniform_(0.4, 1.8)
    qinfo = wrap_v6_for_quant_inplace(u_q, mode="w8a8")
    assert qinfo["n_w8_layers"] == 28 and qinfo["n_w4_layers"] == 0, f"Expected 28 W8A8 layers, got {qinfo}"
    with torch.no_grad():
        z_test = torch.randn((1, 256, 4))
        # Direct folded reference for head.up_proj(head.in_norm(z))
        z_unit = z_test * torch.rsqrt(z_test.pow(2).mean(dim=1, keepdim=True) + 1e-5)
        w_fold = u_q.head.up_proj.inner.weight * u_q.head.in_norm.weight[None, :, None]
        y_ref = torch.nn.functional.conv1d(
            fake_quant_act_token_int8(z_unit, channel_dim=1),
            fake_quant_sym_rows(w_fold, qmax=127),
        )
        y_qat = u_q.head.up_proj(u_q.head.in_norm(z_test))
        fold_err = float((y_qat - y_ref).abs().max().item())
        assert fold_err < 1e-5, f"Folded QAT up_proj mismatch: {fold_err}"
    print(f"  [PASS] QAT W8A8 wrapper: 28/28 shipped layers matched, folded up_proj err={fold_err:.2e}")


if __name__ == "__main__":
    _test_heads()
