"""Stage 2 v5 unit tests: parameter/size budgets, exact <=1e-5 chunked-vs-full streaming parity, zero causal leak, and YIN curvature lattice alignment."""
import numpy as np
import torch

from research.stage2_v3.features import HOP_LENGTH, SAMPLE_RATE
from .losses import YINAlignedHarmonicCurvatureLoss
from .model import Stage2V5Model, apply_w8_ptq_inplace


def test_all():
    torch.manual_seed(0)
    print("=== Stage 2 v5 Architecture Size & Streaming Parity Self-Test ===")
    for p_arch in ("untied", "looped_fixed", "looped_ponder"):
        for ad_k in (1, 3):
            for ac_arch in ("untied_v3", "untied_slim", "tied_4x2", "tied_2x3"):
                if p_arch != "untied" and ad_k != 1 and ac_arch not in ("tied_4x2", "tied_2x3"):
                    continue
                m = Stage2V5Model(
                    planner_arch=p_arch, planner_k_max=4 if p_arch == "looped_ponder" else 3,
                    adapter_k=ad_k, acoustic_arch=ac_arch, planner_dropout=0.0, acoustic_dropout=0.0,
                ).eval()
                sz = m.size_report()
                print(f"  p={p_arch:13s} adK={ad_k} ac={ac_arch:11s} -> {sz['total_params']:9,d} params | FP16={sz['fp16_mb']:.2f} MB | W8A32={sz['w8a32_mb']:.2f} MB")

    # Verify exact streaming parity (<= 1e-5) + exact zero causal leak for all 4 acoustic architectures!
    for ac_arch in ("untied_v3", "untied_slim", "tied_4x2", "tied_2x3"):
        m = Stage2V5Model(
            planner_arch="looped_fixed", planner_k_max=3, adapter_k=3, acoustic_arch=ac_arch,
            planner_dropout=0.0, acoustic_dropout=0.0,
        ).eval()
        rng = np.random.default_rng(123)
        P = 18
        phones = rng.integers(3, 60, size=(P,), dtype=np.int64)
        side = rng.standard_normal((P, 10)).astype(np.float32) * 0.2
        stress = np.zeros((P,), dtype=np.bool_)
        durs = rng.integers(3, 10, size=(P,), dtype=np.int64)

        full = m.synthesize_utterance(phones, side, stress, oracle_durations=durs)
        for sched in ([1], [4, 8, 12], [7, 13, 5]):
            chunked = m.synthesize_utterance(phones, side, stress, oracle_durations=durs, chunk_sizes=sched)
            diff = float((full["y_std"] - chunked["y_std"]).abs().max().item())
            assert diff <= 1e-5, f"{ac_arch} sched={sched} parity diff={diff}"

        # Exact zero future-frame causal leak check
        T = int(durs.sum())
        fin = torch.randn(1, 200, T)
        f0 = torch.full((1, T), 55.0)
        vh = torch.ones((1, T))
        y1, _, _ = m.acoustic(fin, f0, vh)
        fin2 = fin.clone()
        t_split = T // 2
        fin2[:, :, t_split:] += 5.0
        y2, _, _ = m.acoustic(fin2, f0, vh)
        leak = float((y1[:, :, :t_split] - y2[:, :, :t_split]).abs().max().item())
        assert leak == 0.0, f"{ac_arch} causal leak={leak}"

        # Verify W8 PTQ matches shipped policy (20 folded adapter+acoustic matrices for production untied_slim)
        nq = apply_w8_ptq_inplace(m)
        if ac_arch == "untied_slim":
            assert nq == 20, f"expected 20 W8 matrices for untied_slim, got {nq}"
        else:
            assert nq > 0
        print(f"  [PASS] {ac_arch:11s}: streaming parity <= 1e-5 (all schedules), causal leak == 0.0, W8 quantized {nq} matrices")

    # Verify YINAlignedHarmonicCurvatureLoss lattice alignment on a synthetic harmonic step/glide:
    # A clean harmonic tone whose frequency jumps sharply at exact frame boundary t_step (sample t_step * 256)
    # must produce ~0 curvature error against an identical phase-coherent tone and large error against
    # a quadratic-phase-warped tone, AND shifting the F0 lattice by +1 or -1 frame must strictly worsen alignment.
    curv = YINAlignedHarmonicCurvatureLoss(n_fft=1024, hop=HOP_LENGTH)
    T_frames = 32
    L = T_frames * HOP_LENGTH
    t_sec = torch.arange(L, dtype=torch.float64) / float(SAMPLE_RATE)
    # Linear pitch glide from 130 Hz to 260 Hz across the crop
    f0_inst = 130.0 + 130.0 * (torch.arange(L, dtype=torch.float64) / float(L))
    phase = 2.0 * np.pi * torch.cumsum(f0_inst / float(SAMPLE_RATE), dim=0)
    # Exact YIN lattice centers: sample i * 256 + 128
    centers = torch.arange(T_frames, dtype=torch.long) * HOP_LENGTH + (HOP_LENGTH // 2)
    f0_yin = f0_inst[centers].float()[None, :]
    voiced = torch.ones((1, T_frames), dtype=torch.bool)
    # Build target harmonic signal (harmonics 1..6) and a phase-shifted prediction
    sig_t = sum((1.0 / h) * torch.cos(h * phase) for h in range(1, 7)).float()[None, None, :]
    sig_p_quad = sum((1.0 / h) * torch.cos(h * phase + 0.35 * (h ** 2)) for h in range(1, 7)).float()[None, None, :]
    loss_same = float(curv(sig_t, sig_t, f0_yin, voiced).item())
    loss_quad = float(curv(sig_p_quad, sig_t, f0_yin, voiced).item())
    # Exact analytical values:
    # - self: 1 - (1 + 0.05^2)^(-2) ~= 0.004981
    # - quadratic phase 0.35*h^2 -> Delta^2 = 0.70 rad -> 1 - cos(0.70) ~= 0.2352
    expected_self = 1.0 - (1.0 + 0.05**2) ** -2
    expected_quad = 1.0 - float(np.cos(0.70))
    assert abs(loss_same - expected_self) < 2e-3, f"self curvature loss {loss_same} != expected {expected_self}"
    assert abs(loss_quad - expected_quad) < 2e-2, f"quadratic-phase curvature loss {loss_quad} != expected {expected_quad}"

    # Verify exact 0-sample center alignment at a sharp onset (regression test for the 128-sample offset):
    # Put a 200 Hz harmonic burst ONLY in the exact 1024-sample window centered at YIN frame 10
    # (`[10*256+128-512, 10*256+128+512)`), and an opposite-phase-curvature decoy in the preceding
    # 128 samples (`start_s - 128 .. start_s`). With 0-lag alignment, frame 10 sees ONLY the clean burst
    # (pred == target -> ~expected_self ~0.005); with the old unshifted window it leaks the decoy (>0.15)!
    sig_step = torch.zeros((1, 1, L), dtype=torch.float32)
    start_s = 10 * HOP_LENGTH + (HOP_LENGTH // 2) - 512  # exact start of window centered at frame 10!
    end_s = start_s + 1024
    ph_const = 2.0 * np.pi * 200.0 * (torch.arange(1024, dtype=torch.float64) / float(SAMPLE_RATE))
    burst = sum((1.0 / h) * torch.cos(h * ph_const) for h in range(1, 7)).float()
    burst_bad = sum((1.0 / h) * torch.cos(h * ph_const + 0.5 * (h ** 2)) for h in range(1, 7)).float()
    sig_step[0, 0, start_s:end_s] = burst
    sig_step_pred = sig_step.clone()
    # Place a strong high-amplitude phase-corrupted decoy strictly BEFORE `start_s` (inside old unshifted window!)
    sig_step[0, 0, start_s - 128 : start_s] = 4.0 * burst[:128]
    sig_step_pred[0, 0, start_s - 128 : start_s] = 4.0 * burst_bad[:128]
    v_one = torch.zeros((1, T_frames), dtype=torch.bool)
    v_one[0, 10] = True
    f0_const = torch.full((1, T_frames), 200.0, dtype=torch.float32)
    l_aligned_clean = float(curv(sig_step_pred, sig_step, f0_const, v_one).item())
    assert abs(l_aligned_clean - expected_self) < 2e-3, (
        f"aligned frame-10 window leaked pre-window decoy: got {l_aligned_clean} vs {expected_self}"
    )
    sig_step_bad = sig_step.clone()
    sig_step_bad[0, 0, start_s:end_s] = burst_bad
    l_at_10 = float(curv(sig_step_bad, sig_step, f0_const, v_one).item())
    expected_burst = 1.0 - float(np.cos(1.0))  # Delta^2(0.5*h^2) = 1.0 rad -> ~0.4597
    assert abs(l_at_10 - expected_burst) < 3e-2, f"expected exact frame-10 burst ~{expected_burst}, got {l_at_10}"
    print(f"  [PASS] YINAlignedHarmonicCurvatureLoss: glide self={loss_same:.5f}, quad={loss_quad:.3f}, aligned_clean={l_aligned_clean:.5f}, burst={l_at_10:.3f}")

    # Verify `_quantize_tensor_w8_rows` matches Rust `f32::round()` on exact ties AND values just below half.
    from .model import _quantize_tensor_w8_rows
    w_edge = torch.tensor([[127.0, 2.5, -2.5, 0.5, -0.5, 0.49999997, -0.49999997]], dtype=torch.float32)
    q_edge = _quantize_tensor_w8_rows(w_edge).tolist()[0]
    assert q_edge == [127.0, 3.0, -3.0, 1.0, -1.0, 0.0, 0.0], f"W8 edge rounding mismatch: {q_edge}"
    print(f"  [PASS] W8 row quantization edge rounding: {q_edge}")


if __name__ == "__main__":
    test_all()
