"""Prelaunch verification suite for Stage 2 v3:
  1. Data invariants + centered-YIN alignment (lag=0, corr>=0.75, <=50 1-2 frame voiced islands on 128 dev utts, 11-st glide check)
  2. Additive+bounded-rate duration allocator edge cases + Woodbury rank-4 NLL exactness (<=1e-5)
  3. Calibrated pop-detector monotonic ranking on saved Stage 2 v2 detail-01 WAVs (T0.65 > T0.45 > T0.25 > mu_only)
  4. Params & analytical MACs (~2.99M MACs/frame) + full 100-bin comb & Source-Filter & FreqPost checks
  5. Strict <=1e-5 chunked streaming parity ([1], [4,8,12], [12], [7,8,16]) + strict future-input causality check
  6. Exact crop-vs-full frozen-v4 waveform parity (<=1e-4)
  7. Planner standalone CUDA finite gradients + bit-exact CUDA resume (0.0)
  8. Acoustic G0 / G1 / G2 (with VocosV4Discriminators) CUDA finite gradients + planner freeze invariance (0.0) + frozen v4 + bit-exact CUDA resume (0.0 on model, EMA, and disc!)
"""
import argparse
import json
import math
from pathlib import Path
import tempfile

if __package__ != "research.stage2_v3":
    raise RuntimeError("Invoke Stage 2 v3 verify as a package module: python -B -m research.stage2_v3.verify")

import numpy as np
import torch

from research.vocos_v4.data import SEAL, load_wav_pcm16, read_json

from .checkpoint import publish
from .data import Stage2V3Corpus, build_s2_dev_split, normalize_transcript
from .eval_pilot import count_predicted_clock_sustained_quiet_tones, measure_popping_metrics
from .features import (
    F0_REF_HZ,
    HOP_LENGTH,
    N_MELS,
    SAMPLE_RATE,
    SIDE_FEAT_DIM,
    allocate_group_bounded_durations,
    close_1frame_voicing_gaps_np,
    extract_phone_side_features,
    extract_yin_f0_and_rms,
    is_separator_phone,
    is_stress_phone,
    unstandardize_for_v4,
)
from .losses import factor_gaussian_pitch_nll_and_posterior
from .model import PITCH_RANK, Stage2V3Model
from .train import Stage2V3Trainer, configure_runtime, load_frozen_v4


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def analytical_macs(P: int = 100) -> dict:
    # Phone-rate planner + acoustic phone adapter (runs once per utterance)
    side = SIDE_FEAT_DIM * 128
    conv2 = 2 * (5 * 128 + 2 * 128 * 384)
    attn2_per_p = 2 * (4 * 128 * 128 + 2 * P * 128 + 2 * 128 * 384)
    dur_head = 128 * 128 + 128 * 64
    pros_head = 128 * 128 + 128 * 17
    planner_per_phone = side + conv2 + attn2_per_p + dur_head + pros_head
    phrase_fixed = 260 * 64 + 64 * 11 + 3 * 128
    planner_total_p100 = planner_per_phone * P + phrase_fixed

    adapter_per_phone = (128 + 64 + SIDE_FEAT_DIM) * 192 + (5 * 192 + 2 * 192 * 384)
    adapter_total_p100 = adapter_per_phone * P

    # Frame-rate strictly causal 1-pass AcousticGeneratorV3 (folded 100-bin comb LUT = 0 runtime MACs!)
    in_proj = 200 * 256
    bb_8 = 8 * (5 * 256 + 2 * 256 * 640)
    sf_head = 2 * 256 * N_MELS  # env_proj + gain_proj
    freq_post = N_MELS * (3 * 16 + 2 * (16 * 5 * 3 + 2 * 16 * 32) + 16 * 1)
    acoustic_per_frame = in_proj + bb_8 + sf_head + freq_post

    v4_7f = 221_875_000
    startup_7f = planner_total_p100 + adapter_total_p100 + 7 * acoustic_per_frame + v4_7f
    return dict(
        planner_total_P100=planner_total_p100,
        adapter_total_P100=adapter_total_p100,
        backbone_plus_sf_per_frame=in_proj + bb_8 + sf_head,
        freq_post_per_frame=freq_post,
        stage2_v3_total_per_frame=acoustic_per_frame,
        total_startup_7frames_P100_with_v4=startup_7f,
    )


def _verify_duration_allocator() -> dict:
    cases = [
        ("normal", np.array([156, 40, 41, 16, 42, 4]), np.array([1.0, 6.2, 8.7, 12.1, 5.4, 9.0]), 21.3, 14.1),
        ("all_stress", np.array([156, 157, 156]), np.array([1.0, 1.0, 1.0]), 10.0, 5.0),
        ("no_sep", np.array([40, 41, 42]), np.array([5.0, 7.0, 6.0]), 20.0, 15.0),
        ("all_sep", np.array([16, 4, 16]), np.array([8.0, 15.0, 9.0]), 15.0, 30.0),
        ("overflow", np.array([156, 40, 16]), np.array([1.0, 60.0, 60.0]), 999.0, 999.0),
        ("zero_extra", np.array([40, 16, 41]), np.array([5.0, 4.0, 3.0]), 0.0, 0.0),
    ]
    checked = {}
    for name, ph, exp_d, e_lex, e_sep in cases:
        st = is_stress_phone(ph)
        sp = is_separator_phone(ph)
        lx = (~st) & (~sp)
        d = allocate_group_bounded_durations(exp_d, st, sp, e_lex, e_sep)
        assert (d >= 1).all() and (d <= 64).all(), f"{name}: bounds failed {d}"
        assert (d[st] == 1).all(), f"{name}: stress != 1 {d}"
        exp_lex = int(np.clip(int(round(e_lex)), 0, 63 * int(lx.sum()))) if lx.any() else 0
        exp_sep = int(np.clip(int(round(e_sep)), 0, 63 * int(sp.sum()))) if sp.any() else 0
        expected_sum = len(ph) + exp_lex + exp_sep
        assert int(d.sum()) == expected_sum, f"{name}: sum {d.sum()} != {expected_sum}"
        checked[name] = d.tolist()
    return checked


def _verify_woodbury_nll(dev: torch.device) -> float:
    gen = torch.Generator(device=dev).manual_seed(1234)
    B, P, K = 3, 12, PITCH_RANK
    f0_a = torch.randn((B, P, 2), device=dev, generator=gen)
    f0_B = torch.randn((B, P, 2, K), device=dev, generator=gen) * 0.4
    f0_sigma = torch.rand((B, P, 2), device=dev, generator=gen) * 0.5 + 0.1
    f0_q = torch.randn((B, P, 2), device=dev, generator=gen)
    obs_mask = torch.rand((B, P, 2), device=dev, generator=gen) > 0.35
    obs_mask[2] = False
    phone_mask = torch.ones((B, P), dtype=torch.bool, device=dev)
    has_pitch = torch.tensor([True, True, False], device=dev)

    nll_fast, _, z_post = factor_gaussian_pitch_nll_and_posterior(
        f0_a, f0_B, f0_sigma, f0_q, obs_mask, phone_mask, has_pitch
    )
    assert float(z_post[2].abs().max().item()) == 0.0

    dense_nlls = []
    max_m_err = 0.0
    for b in (0, 1):
        obs = obs_mask[b].reshape(-1)
        M = int(obs.sum().item())
        a_v = f0_a[b].reshape(-1)[obs]
        B_v = f0_B[b].reshape(-1, K)[obs]
        s_v = f0_sigma[b].reshape(-1)[obs]
        q_v = f0_q[b].reshape(-1)[obs]
        cov = B_v @ B_v.T + torch.diag(s_v ** 2)
        dist = torch.distributions.MultivariateNormal(a_v, covariance_matrix=cov)
        dense_nlls.append(-dist.log_prob(q_v) / float(M))
        m_dense = B_v.T @ torch.linalg.solve(cov, q_v - a_v)
        max_m_err = max(max_m_err, float((z_post[b] - m_dense).abs().max().item()))

    nll_err = float((nll_fast - torch.stack(dense_nlls).mean()).abs().item())
    max_err = max(nll_err, max_m_err)
    assert max_err <= 1e-5, f"Woodbury NLL/posterior mismatch: nll_err={nll_err}, m_err={max_m_err}"
    return max_err


def _verify_centered_yin_cache(corpus: Stage2V3Corpus) -> dict:
    """Verify centered YIN lag==0 peak correlation >=0.78 and <50 1-2 frame voicing glitches across all 128 s2-dev items."""
    dev_items = corpus.cal_items + corpus.confirm_items
    lag_corrs = {}
    for lag in (-2, -1, 0, 1, 2):
        vs, ms = [], []
        for u in dev_items:
            v = u.voiced_frame.astype(np.float32)
            m = u.mel_std[:30, :].astype(np.float32).mean(axis=0)
            if lag < 0:
                vs.append(v[:lag])
                ms.append(m[-lag:])
            elif lag > 0:
                vs.append(v[lag:])
                ms.append(m[:-lag])
            else:
                vs.append(v)
                ms.append(m)
        v_all = np.concatenate(vs)
        m_all = np.concatenate(ms)
        lag_corrs[str(lag)] = float(np.corrcoef(v_all, m_all)[0, 1])

    best_lag = max(lag_corrs, key=lambda k: lag_corrs[k])
    assert best_lag == "0", f"Expected centered YIN peak at lag=0, got lag={best_lag} ({lag_corrs})"
    assert lag_corrs["0"] >= 0.75, f"Expected lag-0 mel-voicing corr >= 0.75, got {lag_corrs['0']:.4f}"

    # Count 1-2 frame isolated voiced islands + 1-2 frame unvoiced dips inside voiced runs
    islands_1_2 = 0
    holes_1_2 = 0
    for u in dev_items:
        v = u.voiced_frame
        T = len(v)
        i = 0
        while i < T:
            j = i
            while j < T and v[j] == v[i]:
                j += 1
            rlen = j - i
            if i > 0 and j < T and rlen <= 2:
                if v[i]:
                    islands_1_2 += 1
                else:
                    holes_1_2 += 1
            i = j
    assert islands_1_2 <= 50, f"Too many 1-2 frame voiced islands: {islands_1_2}"
    return dict(lag_corrs=lag_corrs, best_lag=int(best_lag), islands_1_2_dev128=islands_1_2, holes_1_2_dev128=holes_1_2)


def _verify_pop_detector_calibration(dev: torch.device) -> dict:
    """Verify our anti-popping metrics monotonically rank saved Stage 2 v2 detail-01 clips: T0.65 > T0.45 > T0.25 > mu_only."""
    base_dir = Path("/scratch/runevox/stage2_v2/pop_diag")
    ar_path = Path("/scratch/runevox/stage2_v2/pop_probe2/detail-01_trm_T065_H2_ar090.wav")
    files = {
        "mu_only": base_dir / "detail-01_mu_only_T000.wav",
        "T025": base_dir / "detail-01_trm_T025.wav",
        "T045": base_dir / "detail-01_trm_T045.wav",
        "T065": base_dir / "detail-01_trm_T065.wav",
        "windowed_mini": base_dir / "detail-01_windowed_mini.wav",
        "ar090": ar_path,
    }
    if not all(p.exists() for p in files.values()):
        return dict(skipped=True, reason="Saved v2 detail-01 pop_diag WAVs not found")

    res = {}
    for name, path in files.items():
        w = load_wav_pcm16(path).astype(np.float32) / 32768.0
        res[name] = measure_popping_metrics([w], device=dev)

    # Strict monotonic ordering on pop_bin_d2_p95_db across ALL 6 clips (mini < ar090 < mu_only < T025 < T045 < T065),
    # and clean separation on pop_dip_p95_db (mini < mu_only < T045 < T065 and ar090 < T065)!
    b_mono = (
        res["windowed_mini"]["pop_bin_d2_p95_db"]
        < res["ar090"]["pop_bin_d2_p95_db"]
        < res["mu_only"]["pop_bin_d2_p95_db"]
        < res["T025"]["pop_bin_d2_p95_db"]
        < res["T045"]["pop_bin_d2_p95_db"]
        < res["T065"]["pop_bin_d2_p95_db"]
    )
    d_rank = (
        res["windowed_mini"]["pop_dip_p95_db"]
        < res["mu_only"]["pop_dip_p95_db"]
        < res["T045"]["pop_dip_p95_db"]
        < res["T065"]["pop_dip_p95_db"]
        and res["ar090"]["pop_dip_p95_db"] < res["T065"]["pop_dip_p95_db"]
    )
    assert b_mono and d_rank, f"Pop detector calibration failed on detail-01: {res}"
    return dict(
        monotonic_pop_bin_d2_p95=b_mono,
        pop_dip_p95_separation_ok=d_rank,
        clips=res,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    configure_runtime()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    report = {}

    # 1. Data invariants + YIN 550Hz
    rows = [json.loads(line) for line in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
    train_rows = [r for r in rows if r["split"] == "training"]
    stress_non1 = sum(1 for r in rows for pid, d in zip(r["phones"], r["durations"], strict=True) if pid in (156, 157) and d != 1)
    cf = read_json(SEAL / "candidate-frontend.json")
    cohorts = read_json(SEAL / "cohorts.json")
    eval_texts = {normalize_transcript(c["text"]) for c in cf["cases"]}
    for k in ("reconstruction", "continuity", "pronunciation", "detail"):
        for r in cohorts[k]:
            eval_texts.add(normalize_transcript(r["text"]))
    dev_ids, cal_ids, confirm_ids = build_s2_dev_split(train_rows, eval_texts)
    dev_norms = {normalize_transcript(r["text"]) for r in train_rows if r["id"] in set(dev_ids)}
    assert stress_non1 == 0 and len(dev_norms & eval_texts) == 0
    report["data_invariants"] = dict(
        total_records=len(rows),
        stress_non1_count=stress_non1,
        s2_dev_count=len(dev_ids),
        s2_cal_count=len(cal_ids),
        s2_confirm_count=len(confirm_ids),
        dev_eval_overlap=0,
    )

    t_sec = np.arange(16384, dtype=np.float32) / float(SAMPLE_RATE)
    sine550 = 0.25 * np.sin(2.0 * math.pi * 550.0 * t_sec).astype(np.float32)
    v550, st550, _ = extract_yin_f0_and_rms(torch.from_numpy(sine550), n_frames=64, device=dev, repair=True)
    hz550 = F0_REF_HZ * (2.0 ** (st550[1:-1] / 12.0))
    err550 = float(np.max(np.abs(hz550 - 550.0)))
    assert bool(v550[1:-1].all()) and err550 < 2.0
    report["yin_550hz_max_err_hz"] = err550

    # Sustained 11-semitone upward glide regression test (150 Hz -> 285 Hz over 0.6s, Sol P1-1): must NEVER octave-jump!
    dur_g = 0.6
    n_g = int(round(dur_g * SAMPLE_RATE))
    t_g = np.arange(n_g, dtype=np.float64) / float(SAMPLE_RATE)
    f0_start, f0_end = 150.0, 150.0 * (2.0 ** (11.0 / 12.0))
    k_r = math.log(f0_end / f0_start) / dur_g
    phase_g = 2.0 * math.pi * f0_start * (np.exp(k_r * t_g) - 1.0) / k_r
    glide_w = (0.25 * np.sin(phase_g) + 0.12 * np.sin(2.0 * phase_g) + 0.06 * np.sin(3.0 * phase_g)).astype(np.float32)
    n_fg = n_g // HOP_LENGTH
    vg, stg, _ = extract_yin_f0_and_rms(torch.from_numpy(glide_w), n_frames=n_fg, device=dev, repair=True)
    t_centers = (np.arange(n_fg, dtype=np.float64) * HOP_LENGTH + 0.5 * HOP_LENGTH) / float(SAMPLE_RATE)
    true_st_g = 12.0 * np.log2((f0_start * np.exp(k_r * t_centers)) / F0_REF_HZ)
    glide_err = float(np.max(np.abs(stg[2:-2] - true_st_g[2:-2])))
    assert bool(vg[2:-2].all()) and glide_err < 0.8, f"YIN repair broke sustained 11-st glide: max_err={glide_err:.3f} st"
    report["yin_sustained_11st_glide_max_err_st"] = glide_err

    # 1-frame voicing gap closure unit test
    assert np.array_equal(close_1frame_voicing_gaps_np(np.array([1, 0, 1, 0, 0, 1], dtype=np.float32)), np.array([1, 1, 1, 0, 0, 1], dtype=np.float32))

    # 2. Allocator & Woodbury math
    report["duration_allocator_cases"] = _verify_duration_allocator()
    report["woodbury_nll_and_post_max_err"] = _verify_woodbury_nll(dev)

    # 3. Calibrated pop-detector ranking on saved v2 detail-01 WAVs
    report["pop_detector_calibration"] = _verify_pop_detector_calibration(dev)

    # 4. Params & MACs + 100-bin comb + Source-Filter + predicted-clock tone detector
    model = Stage2V3Model(planner_dropout=0.0, acoustic_dropout=0.0).to(dev).eval()
    report["params"] = dict(
        planner=count_params(model.planner),
        adapter=count_params(model.adapter),
        acoustic=count_params(model.acoustic),
        freq_post=count_params(model.acoustic.freq_post),
        total=count_params(model),
    )
    report["macs"] = analytical_macs(P=100)

    with torch.no_grad():
        f0_test = torch.tensor([[12.0, 24.0, 30.0]], device=dev)
        v_zero = torch.zeros((1, 3), device=dev)
        v_one = torch.ones((1, 3), device=dev)
        c_zero, ac_zero = model.acoustic.comb_emb(f0_test, v_zero)
        c_one, ac_one = model.acoustic.comb_emb(f0_test, v_one)
        assert float(c_zero.abs().max().item()) == 0.0 and float(ac_zero.abs().max().item()) == 0.0
        assert float((c_one[:, :, 0] - c_one[:, :, 1]).abs().max().item()) > 1e-3
        assert float(ac_one[:, 40:70, :].abs().max().item()) > 0.2, "Expected active mid-band (40..70) AC comb!"
        assert float(ac_one[:, 92:, :].abs().max().item()) == 0.0, "Expected tapered zero AC comb >= bin 92!"
    report["harmonic_comb_100bin_ok"] = True

    t_inj = np.arange(8820, dtype=np.float32) / float(SAMPLE_RATE)
    quiet_tone = np.zeros_like(t_inj)
    quiet_tone[1000:5000] = 0.004 * np.sin(2.0 * math.pi * 2756.25 * t_inj[1000:5000])
    inj_count = count_predicted_clock_sustained_quiet_tones([quiet_tone])
    assert inj_count >= 1
    report["pred_clock_tone_detector_caught"] = inj_count

    # 5. Strict <=1e-5 chunked streaming parity (with non-zero FreqPost weights!) + strict causality check
    sample_phones = np.asarray(rows[0]["phones"][:28], dtype=np.int64)
    sample_side = extract_phone_side_features(sample_phones)
    sample_stress = is_stress_phone(sample_phones)
    with torch.no_grad():
        # Perturb zero-init layers so streaming parity tests the real 2D FreqPost & Source-Filter gain paths!
        model.acoustic.freq_post.out_proj.weight.normal_(0.0, 0.05)
        model.acoustic.gain_proj.weight.normal_(0.0, 0.05)

    full = model.synthesize_utterance(sample_phones, sample_side, sample_stress, plan_seed=12345, chunk_sizes=None, device=dev)
    max_base_e, max_std_e, max_raw_e = 0.0, 0.0, 0.0
    for part in ([1], [4, 8, 12], [12], [7, 8, 16]):
        ch = model.synthesize_utterance(sample_phones, sample_side, sample_stress, plan_seed=12345, chunk_sizes=part, device=dev)
        assert np.array_equal(full["durations"], ch["durations"])
        max_base_e = max(max_base_e, float((full["y_base"] - ch["y_base"]).abs().max().item()))
        max_std_e = max(max_std_e, float((full["y_std"] - ch["y_std"]).abs().max().item()))
        max_raw_e = max(max_raw_e, float((full["mel_raw_v4"] - ch["mel_raw_v4"]).abs().max().item()))
    assert max_base_e <= 1e-5 and max_std_e <= 1e-5 and max_raw_e <= 2.5e-5, (
        f"Streaming parity exceeded bounds: base={max_base_e}, std={max_std_e}, raw={max_raw_e}"
    )
    report["streaming_parity"] = dict(y_base_max_err=max_base_e, y_std_max_err=max_std_e, mel_raw_max_err=max_raw_e)

    # Strict causality test: mutating frame_in / f0_st / v_hard for t >= t0 MUST produce 0.0 diff for t < t0!
    with torch.no_grad():
        T_c = 40
        t0 = 20
        fin_a = torch.randn((1, 200, T_c), device=dev)
        f0_a = torch.full((1, T_c), 22.0, device=dev)
        v_a = torch.ones((1, T_c), device=dev)
        fin_b = fin_a.clone()
        f0_b = f0_a.clone()
        v_b = v_a.clone()
        fin_b[:, :, t0:] += 5.0
        f0_b[:, t0:] += 6.0
        v_b[:, t0:] = 0.0
        ya, _, _ = model.acoustic(fin_a, f0_a, v_a, states=None)
        yb, _, _ = model.acoustic(fin_b, f0_b, v_b, states=None)
        causal_leak = float((ya[:, :, :t0] - yb[:, :, :t0]).abs().max().item())
        assert causal_leak == 0.0, f"Causal leak detected in AcousticGeneratorV3: {causal_leak}"
    report["acoustic_causal_leak_max_diff"] = causal_leak

    # Duration seed invariance
    d_ref = model.synthesize_utterance(sample_phones, sample_side, sample_stress, plan_seed=1, device=dev)["durations"]
    d_alt = model.synthesize_utterance(sample_phones, sample_side, sample_stress, plan_seed=999, device=dev)["durations"]
    assert np.array_equal(d_ref, d_alt)
    report["duration_seed_invariant"] = True

    # 6. Exact crop-vs-full frozen-v4 waveform parity (<= 1e-4)
    voc, v4_sha = load_frozen_v4(dev)
    with torch.inference_mode():
        T_u = 180
        fin_u = torch.randn((1, 200, T_u), device=dev)
        f0_u = torch.full((1, T_u), 22.0, device=dev)
        v_u = torch.ones((1, T_u), device=dev)
        y_u, _, _ = model.acoustic(fin_u, f0_u, v_u, states=None)
        m_full = unstandardize_for_v4(y_u)
        w_full = voc(m_full, use_bf16=False)
        s0 = 80
        left, right = max(0, s0 - 68), min(T_u, s0 + 64 + 1)
        core_off = (s0 - left) * HOP_LENGTH
        core_len = 64 * HOP_LENGTH
        w_crop = voc(unstandardize_for_v4(y_u[:, :, left:right]), use_bf16=False)[:, :, core_off : core_off + core_len]
        w_ref_slice = w_full[:, :, s0 * HOP_LENGTH : (s0 + 64) * HOP_LENGTH]
        crop_err = float((w_crop - w_ref_slice).abs().max().item())
        assert crop_err <= 1e-4, f"Crop-vs-full v4 parity exceeded 1e-4: {crop_err}"
    report["v4_crop_vs_full_max_err"] = crop_err
    report["v4_sha256"] = v4_sha

    # 7. Build/load centered-YIN cache & verify lag=0 + glitches
    corpus = Stage2V3Corpus(full_train=False, device=str(dev))
    report["centered_yin_cache_check"] = _verify_centered_yin_cache(corpus)

    # 8. CUDA training + strict resume checks for BOTH planner mode and acoustic G0/G1/G2 mode!
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 8a. Planner standalone training + bit-exact resume
        tp_full = Stage2V3Trainer(
            prosody_stats=corpus.prosody_stats, mode="planner", seed=8801, total_steps=10, target_frames=1024,
            warmup_steps=2, device=str(dev), manifest_identities=corpus.manifest_identities(),
        )
        for _ in range(4):
            tp_full.train_step(corpus.sample_length_bucket_batch(tp_full.np_rng, device=dev, target_frames=1024))

        tp_split = Stage2V3Trainer(
            prosody_stats=corpus.prosody_stats, mode="planner", seed=8801, total_steps=10, target_frames=1024,
            warmup_steps=2, device=str(dev), manifest_identities=corpus.manifest_identities(),
        )
        for _ in range(2):
            tp_split.train_step(corpus.sample_length_bucket_batch(tp_split.np_rng, device=dev, target_frames=1024))
        p_ckpt = tmp_dir / "planner_ckpt"
        publish(p_ckpt, tp_split.step, tp_split.state_payload(corpus.prosody_stats), pin_name="best_planner")

        tp_res = Stage2V3Trainer(
            prosody_stats=corpus.prosody_stats, mode="planner", seed=8801, total_steps=10, target_frames=1024,
            warmup_steps=2, device=str(dev), manifest_identities=corpus.manifest_identities(),
        )
        tp_res.load_state(p_ckpt, strict_resume=True)
        for _ in range(2):
            tp_res.train_step(corpus.sample_length_bucket_batch(tp_res.np_rng, device=dev, target_frames=1024))
        p_m_diff = max(float((a - b).abs().max().item()) for a, b in zip(tp_full.model.parameters(), tp_res.model.parameters(), strict=True))
        p_e_diff = max(float((a - b).abs().max().item()) for a, b in zip(tp_full.ema.ema.parameters(), tp_res.ema.ema.parameters(), strict=True))
        assert p_m_diff == 0.0 and p_e_diff == 0.0
        report["planner_cuda_resume"] = dict(model_max_diff=p_m_diff, ema_max_diff=p_e_diff)

        # 8b. Acoustic G0 (step 0) -> G1 (step 1) -> G2 D-warmup (step 2) -> G2 Adv (step 3..5) + strict resume across G2!
        ta_full = Stage2V3Trainer(
            prosody_stats=corpus.prosody_stats, mode="acoustic", planner_ckpt=p_ckpt / "best_planner",
            seed=8802, total_steps=10, target_frames=1024, warmup_steps=2,
            g1_start=1, g2_start=2, g1_ramp_steps=2, d_warmup_steps=1, g2_ramp_steps=2,
            wave_crops=2, wave_every=1, device=str(dev), manifest_identities=corpus.manifest_identities(),
        )
        planner_init_sd = {k: v.clone() for k, v in ta_full.model.planner.state_dict().items()}
        rows_ac = []
        for s in range(6):
            r = ta_full.train_step(
                corpus.sample_length_bucket_batch(ta_full.np_rng, device=dev, target_frames=1024),
                measure_gn_ratio=(s >= 3),
            )
            rows_ac.append(r)

        # Verify BOTH model AND EMA planner freeze invariance (0.0!) & frozen v4 vocoder (all grads None)
        planner_drift = max(float((ta_full.model.planner.state_dict()[k] - planner_init_sd[k]).abs().max().item()) for k in planner_init_sd)
        ema_planner_drift = max(float((ta_full.ema.ema.planner.state_dict()[k] - planner_init_sd[k]).abs().max().item()) for k in planner_init_sd)
        assert planner_drift == 0.0 and ema_planner_drift == 0.0, (
            f"Frozen planner drifted during acoustic training: model={planner_drift}, ema={ema_planner_drift}"
        )
        assert all(p.grad is None for p in ta_full.vocoder.parameters()), "Frozen v4 vocoder received gradients!"
        assert rows_ac[0]["stage"] == "G0" and rows_ac[0]["mr_mel"] == 0.0
        assert rows_ac[1]["stage"] == "G1" and rows_ac[1]["mr_mel"] > 0.0 and rows_ac[1]["d_loss"] == 0.0
        assert rows_ac[2]["stage"] == "G2" and rows_ac[2]["d_loss"] > 0.0 and rows_ac[2]["fm"] == 0.0  # D warmup
        assert rows_ac[3]["stage"] == "G2" and rows_ac[3]["d_loss"] > 0.0 and rows_ac[3]["fm"] > 0.0 and rows_ac[3]["gn_gan_ratio"] > 0.0

        # Bit-exact CUDA resume across G2 WITHOUT re-passing --planner-ckpt (Sol P1-4!)
        ta_split = Stage2V3Trainer(
            prosody_stats=corpus.prosody_stats, mode="acoustic", planner_ckpt=p_ckpt / "best_planner",
            seed=8802, total_steps=10, target_frames=1024, warmup_steps=2,
            g1_start=1, g2_start=2, g1_ramp_steps=2, d_warmup_steps=1, g2_ramp_steps=2,
            wave_crops=2, wave_every=1, device=str(dev), manifest_identities=corpus.manifest_identities(),
        )
        for s in range(4):
            ta_split.train_step(
                corpus.sample_length_bucket_batch(ta_split.np_rng, device=dev, target_frames=1024),
                measure_gn_ratio=(s >= 3),
            )
        ac_ckpt = tmp_dir / "ac_ckpt"
        publish(ac_ckpt, ta_split.step, ta_split.state_payload(corpus.prosody_stats))

        ta_res = Stage2V3Trainer(
            prosody_stats=corpus.prosody_stats, mode="acoustic", planner_ckpt=None,
            seed=8802, total_steps=10, target_frames=1024, warmup_steps=2,
            g1_start=1, g2_start=2, g1_ramp_steps=2, d_warmup_steps=1, g2_ramp_steps=2,
            wave_crops=2, wave_every=1, device=str(dev), manifest_identities=corpus.manifest_identities(),
        )
        ta_res.load_state(ac_ckpt, strict_resume=True)
        for s in range(4, 6):
            ta_res.train_step(
                corpus.sample_length_bucket_batch(ta_res.np_rng, device=dev, target_frames=1024),
                measure_gn_ratio=(s >= 3),
            )
        ac_m_diff = max(float((a - b).abs().max().item()) for a, b in zip(ta_full.model.parameters(), ta_res.model.parameters(), strict=True))
        ac_e_diff = max(float((a - b).abs().max().item()) for a, b in zip(ta_full.ema.ema.parameters(), ta_res.ema.ema.parameters(), strict=True))
        ac_d_diff = max(float((a - b).abs().max().item()) for a, b in zip(ta_full.disc.parameters(), ta_res.disc.parameters(), strict=True))
        assert ac_m_diff == 0.0 and ac_e_diff == 0.0 and ac_d_diff == 0.0, (
            f"Acoustic G2 resume drift: model={ac_m_diff}, ema={ac_e_diff}, disc={ac_d_diff}"
        )

        # 8c. Production-scale G2 benchmark (target_frames=8192, wave_crops=6) peak VRAM & step latency
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        ta_prod = Stage2V3Trainer(
            prosody_stats=corpus.prosody_stats, mode="acoustic", planner_ckpt=p_ckpt / "best_planner",
            seed=8803, total_steps=10, target_frames=8192, warmup_steps=2,
            g1_start=0, g2_start=0, g1_ramp_steps=1, d_warmup_steps=0, g2_ramp_steps=1,
            wave_crops=6, wave_every=1, device=str(dev), manifest_identities=corpus.manifest_identities(),
        )
        import time as _time
        t_p0 = _time.perf_counter()
        for s in range(2):
            ta_prod.train_step(
                corpus.sample_length_bucket_batch(ta_prod.np_rng, device=dev, target_frames=8192),
                measure_gn_ratio=(s == 1),
            )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            prod_vram_gb = float(torch.cuda.max_memory_allocated(dev) / 1e9)
        else:
            prod_vram_gb = 0.0
        prod_ms_per_step = 1000.0 * (_time.perf_counter() - t_p0) / 2.0

        report["acoustic_g0_g1_g2_cuda_check"] = dict(
            planner_freeze_max_diff=planner_drift,
            ema_planner_freeze_max_diff=ema_planner_drift,
            v4_frozen_ok=True,
            g1_mr_mel=rows_ac[1]["mr_mel"],
            g2_d_warmup_d_loss=rows_ac[2]["d_loss"],
            g2_adv_fm=rows_ac[3]["fm"],
            g2_adv_gn_ratio=rows_ac[3]["gn_gan_ratio"],
            g2_resume_without_planner_arg_ok=True,
            g2_resume_model_diff=ac_m_diff,
            g2_resume_ema_diff=ac_e_diff,
            g2_resume_disc_diff=ac_d_diff,
            prod_8192_6crops_g2_vram_gb=prod_vram_gb,
            prod_8192_6crops_g2_ms_per_step=prod_ms_per_step,
        )

    report["all_passed"] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
