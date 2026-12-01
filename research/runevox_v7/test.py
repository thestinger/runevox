"""Unit tests for RuneVox v7 features, A=S*L knot operator, and all 4 PhonePlannerV7 heads."""
from __future__ import annotations

if __package__ != "research.runevox_v7":
    raise RuntimeError("Invoke via: ./research/runevox_v7/run.sh test")

import numpy as np
import torch

from .data import F0_KNOT_SCALE_ST
from .features import (
    PHONE_SYMBOLS,
    SIDE_FEAT_DIM_V7,
    apply_voicing_morphology_np,
    build_acoustic_knot_spans,
    build_knot_render_matrix_np,
    extract_phone_side_features_v7,
    fit_shared_knots_ls_np,
    make_continuous_f0_target_np,
    phone_classes_np,
    render_shared_knots_np,
    render_shared_knots_torch,
)
from .model_unified import RuneVoxV7Unified
from .planner import PhonePlannerV7
from .quant import wrap_v7_for_qat_inplace
from .track_f0 import ComplementaryViterbiTracker
from .train_planner import compute_prosody_head_loss


def test_morphology():
    v = np.array([0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1], dtype=bool)
    out = apply_voicing_morphology_np(v, min_voiced_run=2, max_uv_gap=2)
    exp = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1], dtype=bool)
    assert np.array_equal(out, exp), f"got {out.astype(int)} != {exp.astype(int)}"


def test_knot_operator_parity():
    # Sequence with primary & secondary stress tokens (#156, #157)
    phones = np.array([156, 51, 64, 16, 157, 72, 62, 4], dtype=np.int64)
    durs = np.array([1, 10, 5, 4, 1, 12, 6, 8], dtype=np.int64)
    A, ac_idx = build_knot_render_matrix_np(phones, durs, smooth=True)
    assert len(ac_idx) == 6  # 2 stress tokens excluded from knots!
    assert A.shape == (int(durs.sum()), 2 * 6 + 1)

    rng = np.random.default_rng(7)
    k = rng.normal(22.0, 3.0, size=A.shape[1]).astype(np.float32)
    y_mat = (A @ k.astype(np.float64)).astype(np.float32)
    y_fast = render_shared_knots_np(k, phones, durs, smooth=True)
    y_pt = render_shared_knots_torch(torch.from_numpy(k), phones, durs, smooth=True).numpy()
    assert np.max(np.abs(y_mat - y_fast)) < 1e-5
    assert np.max(np.abs(y_mat - y_pt)) < 1e-5

    # Exact fit recovery on smooth signal
    T = int(durs.sum())
    t_grid = np.linspace(0.0, 2.0 * np.pi, T)
    f_true = (22.0 + 4.0 * np.sin(t_grid)).astype(np.float32)
    v = np.ones(T, dtype=bool)
    v[15:20] = False
    f_tilde, w_f, mu_u = make_continuous_f0_target_np(f_true, v, np.ones(T, dtype=np.float32))
    k_star, kw, _ = fit_shared_knots_ls_np(f_tilde, w_f, phones, durs, mu_u)
    f_rec = render_shared_knots_np(k_star, phones, durs, smooth=True)
    rmse = float(np.sqrt(np.mean((f_rec[v] - f_true[v]) ** 2)))
    assert rmse < 0.25, f"Unexpectedly high knot fit RMSE: {rmse}"


def test_side_features_and_all_heads():
    phones = np.array([156, 51, 64, 16, 156, 72, 62, 6], dtype=np.int64)  # ends with '?' (id 6)
    assert PHONE_SYMBOLS[6] == "?"
    sf = extract_phone_side_features_v7(phones)
    assert sf.shape == (len(phones), SIDE_FEAT_DIM_V7)
    # Question mark (group 2 -> col 13+2 = 15) broadcast to ALL phones in the clause!
    assert np.all(sf[:, 15] == 1.0)
    # Primary stress flag (col 19) active for both lexical words!
    assert sf[1, 19] == 1.0 and sf[5, 19] == 1.0 and sf[3, 19] == 0.0

    pcls = phone_classes_np(phones)
    durs = np.array([1, 10, 5, 4, 1, 12, 6, 8], dtype=np.int64)
    ac_idx, starts, ends = build_acoustic_knot_spans(phones, durs)
    N = len(ac_idx)

    for head in ("det", "flow", "crf", "slope"):
        m = PhonePlannerV7(head_type=head, dim=128, expansion=256, side_dim=SIDE_FEAT_DIM_V7, dropout=0.0)
        rep = m.param_count_report()
        # Synthetic batch test for training loss & backward
        B = 2
        P = len(phones)
        batch = dict(
            phones=torch.from_numpy(phones)[None].repeat(B, 1),
            pclass=torch.from_numpy(pcls)[None].repeat(B, 1),
            side_feats_22=torch.from_numpy(sf)[None].repeat(B, 1, 1),
            phone_mask=torch.ones((B, P), dtype=torch.bool),
            phone_lens=torch.full((B,), P, dtype=torch.long),
            is_stress=torch.from_numpy((phones == 156) | (phones == 157))[None].repeat(B, 1),
            is_sep=torch.from_numpy((phones == 16) | ((phones >= 1) & (phones <= 15)))[None].repeat(B, 1),
            ac_idx=torch.from_numpy(ac_idx)[None].repeat(B, 1),
            ac_mask=torch.ones((B, N), dtype=torch.bool),
            ac_lens=torch.full((B,), N, dtype=torch.long),
            ac_log_dur=torch.zeros((B, N + 1), dtype=torch.float32),
            kn_mask=torch.ones((B, N + 1), dtype=torch.bool),
            y_knots=torch.randn((B, N + 1, 4)) * 0.5,
            w_f0_knots=torch.ones((B, N + 1, 2)),
            has_pitch=torch.ones((B,), dtype=torch.bool),
        )
        ctx = m.encode_context(batch["phones"], batch["pclass"], batch["side_feats_22"], batch["phone_mask"], batch["phone_lens"], batch["is_stress"], batch["is_sep"])
        _, h_kn = m.gather_acoustic_with_eos(ctx["h_phone"], batch["ac_idx"], batch["ac_mask"], batch["ac_lens"])
        loss, st = compute_prosody_head_loss(m, h_kn, batch, ctx["base_mean"])
        assert torch.isfinite(loss), f"Nonfinite loss for {head}"
        loss.backward()

        # Inference plan_utterance check
        m.eval()
        plan = m.plan_utterance(phones, pcls, sf, (phones == 156) | (phones == 157), oracle_durations=durs, prosody_temp=0.7)
        assert len(plan["f0_st_frame"]) == int(durs.sum())
        assert np.all(np.isfinite(plan["f0_st_frame"]))
        print(f"  [PASS] head={head:5s} params={rep['total_params']:,} ({rep['w8_mb']:.2f} MB W8) loss={float(loss.item()):.3f}")


def test_eos_channel_invariance_and_qat_count_and_short_tracker():
    # 1. Verify ProsodyFlow ignores unused EOS midpoint channels [1, 3].
    torch.manual_seed(0)
    m = PhonePlannerV7(head_type="flow", dim=192, expansion=512, side_dim=SIDE_FEAT_DIM_V7, flow_dim=128, dropout=0.0).eval()
    phones = np.array([156, 51, 64, 16, 72, 62, 4], dtype=np.int64)
    pcls = phone_classes_np(phones)
    sf = extract_phone_side_features_v7(phones)
    stress = (phones == 156) | (phones == 157)
    n_ac = int(np.sum(~stress))
    y0_a = np.random.default_rng(1).standard_normal((n_ac + 1, 4)).astype(np.float32)
    y0_b = y0_a.copy()
    y0_b[n_ac, 1] = 1e38
    y0_b[n_ac, 3] = -1e38
    pa = m.plan_utterance(phones, pcls, sf, stress, base_temp=0.0, prosody_temp=4.0, flow_steps=4, flow_y0=y0_a)
    pb = m.plan_utterance(phones, pcls, sf, stress, base_temp=0.0, prosody_temp=4.0, flow_steps=4, flow_y0=y0_b)
    assert np.all(np.isfinite(pb["f0_st_frame"])) and np.all(np.isfinite(pb["log_rms_frame"]))
    assert np.allclose(pa["f0_st_frame"], pb["f0_st_frame"], atol=1e-6), "EOS unused channels leaked into F0!"
    assert np.allclose(pa["log_rms_frame"], pb["log_rms_frame"], atol=1e-6), "EOS unused channels leaked into RMS!"

    # 2. Verify exact 53 folded W8A8 matrices wrapped in Python QAT, and idempotency on re-wrap.
    uni = RuneVoxV7Unified(planner_head="flow", planner_dim=192, planner_exp=512, planner_side_dim=SIDE_FEAT_DIM_V7, planner_flow_dim=128).eval()
    qinfo = wrap_v7_for_qat_inplace(uni, quantize_planner=True)
    assert qinfo["n_planner"] == 25 and qinfo["n_acoustic"] == 28 and qinfo["n_wrapped"] == 53, f"Bad QAT count: {qinfo}"
    qinfo2 = wrap_v7_for_qat_inplace(uni, quantize_planner=True)
    assert qinfo2["n_wrapped"] == 0, f"Re-wrapping should be idempotent, got {qinfo2}"
    _ = uni.planner.plan_utterance(phones, pcls, sf, stress, base_temp=0.0, prosody_temp=0.85, flow_steps=4)

    # 3. Verify ComplementaryViterbiTracker handles short 1-, 2-, and 3-frame clips cleanly.
    tracker = ComplementaryViterbiTracker(device=torch.device("cpu"))
    for n_f in (1, 2, 3):
        wav = np.zeros(n_f * 256, dtype=np.float32)
        f0_st, voiced, v_soft, conf, log_rms = tracker.track_utterance(wav, n_frames=n_f)
        assert len(f0_st) == n_f and np.all(np.isfinite(f0_st)) and np.all(np.isfinite(log_rms))
    print("  [PASS] EOS invariance, 53-matrix QAT wrapping, and 1..3-frame tracker")


if __name__ == "__main__":
    test_morphology()
    test_knot_operator_parity()
    test_side_features_and_all_heads()
    test_eos_channel_invariance_and_qat_count_and_short_tracker()
    print("[v7-test] ALL UNIT TESTS PASSED!")
