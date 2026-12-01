"""Prelaunch verification suite and RTX 5090 timing pilots for Stage 1 v4 (`snake_base` vs `snake_harm`)."""
import argparse
import json
import math
from pathlib import Path
import statistics
import tempfile
import time
import wave

if __package__ != "research.vocos_v4":
    raise RuntimeError("Invoke Stage 1 v4 verify as a package module: python -B -m research.vocos_v4.verify")

import numpy as np
import torch

from . import data as vocos_data
from .audit import audit_pair
from .checkpoint import (
    IMPORT_CODE_IDENTITIES,
    checkpoint_state_sha256,
    has_pin_at_step,
    load_checkpoint,
    publish,
)
from .data import ROOT, RUNS, SEAL, VocosCorpus, file_hash, load_wav_pcm16, read_json
from .features import HOP_LENGTH, SAMPLE_RATE, StreamingOLA, analysis_stft, istft_same_ola, periodic_hann
from .gate import (
    ExternalWaveformCritics,
    _check_model_streaming_parity,
    evaluate_final_gate,
    evaluate_pilot_comparison,
    paired_bootstrap_capped_gap_ci,
)
from .listen import COHORTS_SHA256, MINI_SHA, build_pack
from .losses import HarmonicCurvatureLoss
from .model import build_generator
from .train import (
    VocosV4Trainer,
    configure_runtime,
    finalize_run_if_complete,
    hold_cosine_multiplier,
    prepare_run_directory,
)


def _folded_param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for name, p in model.named_parameters() if not name.endswith(".parametrizations.weight.original0"))


def _measure_macs_per_mel_frame(model: torch.nn.Module, n_frames: int = 10) -> int:
    total_macs = 0
    hooks = []

    def _hook(mod, inp, out):
        nonlocal total_macs
        if isinstance(mod, torch.nn.Conv1d):
            total_macs += mod.out_channels * (mod.in_channels // mod.groups) * mod.kernel_size[0] * out.shape[-1]
        elif isinstance(mod, torch.nn.ConvTranspose1d):
            total_macs += mod.in_channels * (mod.out_channels // mod.groups) * mod.kernel_size[0] * inp[0].shape[-1]
        elif isinstance(mod, torch.nn.Linear):
            total_macs += mod.in_features * mod.out_features * int(np.prod(inp[0].shape[:-1]))

    for mod in model.modules():
        if isinstance(mod, (torch.nn.Conv1d, torch.nn.ConvTranspose1d, torch.nn.Linear)):
            hooks.append(mod.register_forward_hook(_hook))
    try:
        with torch.inference_mode():
            model(torch.zeros(1, 100, n_frames))
    finally:
        for h in hooks:
            h.remove()
    return total_macs // n_frames


def check_stft_streaming_and_crops() -> dict:
    rt = {}
    row = read_json(SEAL / "cohorts.json")["reconstruction"][0]
    pcm = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"])
    x64 = torch.from_numpy(pcm.astype(np.float64) / 32768.0)

    for n_fft, hop in ((1024, 256), (16, 4)):
        win64 = periodic_hann(n_fft, dtype=torch.float64)
        nf = len(x64) // hop
        spec = analysis_stft(x64, window=win64, n_frames=nf, n_fft=n_fft, hop_length=hop)
        rec = istft_same_ola(spec, window=win64, n_fft=n_fft, hop_length=hop)
        err = float((rec - x64[: nf * hop]).abs().max().item())
        assert err < 1e-13, f"FP64 round-trip failed for {(n_fft, hop)}: {err}"
        rt[f"fp64_rt_{n_fft}_{hop}"] = err

        win32 = periodic_hann(n_fft, dtype=torch.float32)
        max_ola = 0.0
        for t_sub, pats in [(1, ([1],)), (2, ([1, 1], [2])), (37, ([1] * 37, [7, 13, 17]))]:
            rng = torch.Generator().manual_seed(55 + n_fft + t_sub)
            s = torch.complex(torch.randn(n_fft // 2 + 1, t_sub, generator=rng), torch.randn(n_fft // 2 + 1, t_sub, generator=rng))
            s[0].imag.zero_()
            s[-1].imag.zero_()
            ref = istft_same_ola(s, window=win32, n_fft=n_fft, hop_length=hop)
            for pat in pats:
                ola = StreamingOLA(n_fft=n_fft, hop_length=hop, device="cpu", dtype=torch.float32)
                chunks, pos = [], 0
                for c in pat:
                    chunks.append(ola.push(s[:, pos : pos + c]))
                    pos += c
                chunks.append(ola.flush())
                got = torch.cat(chunks)
                assert got.shape == ref.shape == (t_sub * hop,)
                max_ola = max(max_ola, float((got - ref).abs().max().item()))
        assert max_ola < 1e-5
        rt[f"stream_ola_{n_fft}_{hop}"] = max_ola

    torch.manual_seed(101)
    m = build_generator("snake_base").eval()
    n_params = sum(p.numel() for p in m.parameters())
    n_folded = _folded_param_count(m)
    macs_per_frame = _measure_macs_per_mel_frame(m)

    # Empty chunk + double flush rejection
    st_empty = m.init_stream(device="cpu")
    assert m.stream_chunk(torch.empty(1, 100, 0), st_empty).numel() == 0
    assert m.stream_flush(st_empty).numel() == 0
    double_flush_rejected = False
    try:
        m.stream_flush(st_empty)
    except RuntimeError:
        double_flush_rejected = True
    assert double_flush_rejected

    # 7 input mels finalize >= 6 complete output hops (1,536 samples) before flush (1-mel-frame = 11.61 ms lookahead!)
    mel7 = torch.randn(1, 100, 7, generator=torch.Generator().manual_seed(303))
    st7 = m.init_stream(device="cpu")
    emitted_7 = m.stream_chunk(mel7, st7)
    assert emitted_7.shape[0] >= 6 * HOP_LENGTH, f"7 mels emitted only {emitted_7.shape[0]} < 1536"

    # Streaming parity across T=1,2,6,7,67 and partitions 1,6,7,16,32
    max_err = 0.0
    for nf, pats in [
        (1, ([1],)),
        (2, ([1, 1],)),
        (6, ([1] * 6, [6])),
        (7, ([1] * 7, [7])),
        (67, ([1] * 67, [6] * 11 + [1], [7] * 9 + [4], [16, 16, 16, 16, 3], [32, 32, 3])),
    ]:
        mel = torch.randn(1, 100, nf, generator=torch.Generator().manual_seed(700 + nf))
        with torch.inference_mode():
            ref = m(mel, use_bf16=False)[0, 0]
        for pat in pats:
            st = m.init_stream(device="cpu")
            parts, pos = [], 0
            for c in pat:
                parts.append(m.stream_chunk(mel[:, :, pos : pos + c], st))
                pos += c
            parts.append(m.stream_flush(st))
            got = torch.cat(parts)
            assert got.shape == ref.shape == (nf * HOP_LENGTH,)
            err = float((got - ref).abs().max().item())
            max_err = max(max_err, err)
            assert err < 1e-5, f"Streaming err {err} for T={nf}, pat={pat}"

    # Verify exact 68/1 crop interior equivalence vs whole-utterance forward!
    mel_long = torch.randn(1, 100, 160, generator=torch.Generator().manual_seed(808))
    with torch.inference_mode():
        full_w = m(mel_long, use_bf16=False)[0, 0]
        s = 75
        crop = mel_long[:, :, s - m.left_context : s + 64 + m.right_context]
        crop_w = m(crop, use_bf16=False)[0, 0]
        core_lo = m.left_context * HOP_LENGTH
        crop_err = float((crop_w[core_lo : core_lo + 64 * HOP_LENGTH] - full_w[s * HOP_LENGTH : (s + 64) * HOP_LENGTH]).abs().max().item())
    assert crop_err < 1e-5, f"68/1 crop interior mismatch vs whole-utterance: {crop_err}"

    # Ambient CUDA BF16 autocast isolation
    ac_err = None
    if torch.cuda.is_available():
        m_gpu = build_generator("snake_base").eval().cuda()
        m_gpu.load_state_dict(m.state_dict(), strict=True)
        mel7_gpu = mel7.cuda()
        with torch.inference_mode():
            ref_gpu = m_gpu(mel7_gpu, use_bf16=False)[0, 0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                st_ac = m_gpu.init_stream(device="cuda")
                y_c = m_gpu.stream_chunk(mel7_gpu, st_ac)
                y_f = m_gpu.stream_flush(st_ac)
        assert y_c.dtype == torch.float32 and y_f.dtype == torch.float32
        ac_err = float((torch.cat((y_c, y_f)) - ref_gpu).abs().max().item())
        assert ac_err < 1e-5

    return dict(
        roundtrip=rt,
        trainable_params=n_params,
        folded_params=n_folded,
        macs_per_mel_frame=macs_per_frame,
        samples_from_7_mels=int(emitted_7.shape[0]),
        streaming_max_abs_err=max_err,
        crop_68_1_interior_err=crop_err,
        autocast_cuda_stream_err=ac_err,
        terminal_state_enforced=True,
    )


def check_parity_harm_loss_and_recovery(val_corpus: VocosCorpus) -> dict:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.backends.cudnn.benchmark is False
    assert "mel_stats_12483" in IMPORT_CODE_IDENTITIES

    # 1. Hold-cosine schedule check (250 warmup, 40k hold, 150k cosine to 0.1)
    assert abs(hold_cosine_multiplier(0, 250, 40000, 150000, 0.1) - 1.0 / 250.0) < 1e-9
    assert abs(hold_cosine_multiplier(249, 250, 40000, 150000, 0.1) - 1.0) < 1e-9
    assert abs(hold_cosine_multiplier(40000, 250, 40000, 150000, 0.1) - 1.0) < 1e-9
    assert abs(hold_cosine_multiplier(95000, 250, 40000, 150000, 0.1) - 0.55) < 1e-9
    assert abs(hold_cosine_multiplier(150000, 250, 40000, 150000, 0.1) - 0.1) < 1e-9

    # 2. Differentiable HarmonicCurvatureLoss sanity: identity, polarity, 80 Hz 69-sample shift invariance, and unvoiced grad safety!
    h_loss = HarmonicCurvatureLoss().to(device)
    gt_w = torch.from_numpy(val_corpus.items[0].pcm16[: 64 * HOP_LENGTH].astype(np.float32) / 32768.0).to(device)[None, None]
    l_id = float(h_loss(gt_w, gt_w).item())
    l_flip = float(h_loss(-gt_w, gt_w).item())
    assert l_id < 1e-6 and l_flip < 1e-6, f"HarmonicCurvatureLoss failed identity/polarity: {l_id}, {l_flip}"
    t80 = np.arange(SAMPLE_RATE, dtype=np.float64) / SAMPLE_RATE
    h80 = sum((0.25 / h) * np.sin(2.0 * math.pi * h * 80.0 * t80 + 0.3 * h * h) for h in range(1, 14))
    h80_t = torch.from_numpy(h80.astype(np.float32)).to(device)[None, None]
    h80_shift = torch.from_numpy(np.roll(h80, 69).astype(np.float32)).to(device)[None, None]
    l_shift80 = float(h_loss(h80_shift, h80_t).item())
    assert l_shift80 < 1e-3, f"HarmonicCurvatureLoss failed 80 Hz 69-sample shift invariance: {l_shift80}"
    # Unvoiced silence crop must stay attached to autograd graph (no detached scalar crash!)
    silent = torch.zeros((1, 1, 2048), dtype=torch.float32, device=device, requires_grad=True)
    l_sil = h_loss(silent, torch.zeros_like(silent))
    g_sil = torch.autograd.grad(l_sil, [silent])[0]
    assert float(l_sil.item()) == 0.0 and float(g_sil.abs().max().item()) == 0.0
    pert = (gt_w + 0.02 * torch.randn_like(gt_w)).detach().requires_grad_(True)
    l_pert = h_loss(pert, gt_w)
    l_pert.backward()
    assert torch.isfinite(l_pert) and l_pert.item() > 1e-4 and torch.isfinite(pert.grad).all() and pert.grad.abs().max().item() > 0

    # Verify capped-gap bootstrap CI rejects an Arm F gain where raw f[i] > e[i] on every item
    # (so raw CI > 0) yet capped gap closure CI hits 0.0 because e exceeds 1.0 in >=2.5% of draws!
    gt_fix = [1.0] * 16
    v1_fix = [0.0] * 16
    cap_ci_pos = paired_bootstrap_capped_gap_ci([1.05] * 16, [0.85] * 16, gt_fix, v1_fix)
    assert cap_ci_pos["mean_diff"] >= 0.10 and cap_ci_pos["ci95_lo"] > 0.0
    e_var = [1.15] * 8 + [0.63] * 8  # mean = 0.89, exceeds 1.0 whenever >=11 high items are drawn (~10.5% of draws)
    f_var = [1.20] * 8 + [0.85] * 8  # mean = 1.025, strictly > e_var on every single item
    cap_ci_zero = paired_bootstrap_capped_gap_ci(f_var, e_var, gt_fix, v1_fix)
    assert cap_ci_zero["mean_diff"] >= 0.10 and cap_ci_zero["ci95_lo"] <= 0.0

    # 3. Bit-identical generator & critic init + identical 68/1 crops between snake_base and snake_harm
    te = VocosV4Trainer(arm="snake_base", seed=220401, total_steps=150000, batch_size=4, scored_frames=64, device=device)
    tf = VocosV4Trainer(arm="snake_harm", seed=220401, total_steps=150000, batch_size=4, scored_frames=64, device=device)
    g_diff = max(float((pe - pf).abs().max().item()) for pe, pf in zip(te.g.parameters(), tf.g.parameters(), strict=True))
    d_diff = max(float((pe - pf).abs().max().item()) for pe, pf in zip(te.d.parameters(), tf.d.parameters(), strict=True))
    assert g_diff == 0.0 and d_diff == 0.0
    be = val_corpus.sample_batch(4, 64, te.np_rng, te.device, left_ctx=te.g.left_context, right_ctx=te.g.right_context)
    bf = val_corpus.sample_batch(4, 64, tf.np_rng, tf.device, left_ctx=tf.g.left_context, right_ctx=tf.g.right_context)
    assert be["ids"] == bf["ids"] and torch.equal(be["target"], bf["target"])

    # 4. Multi-step bit-exact post-resume continuation for BOTH snake_base and snake_harm
    with tempfile.TemporaryDirectory() as tmp:
        loaded_ids = {
            "manifest/training-records.jsonl": val_corpus.records_sha256,
            "manifest/cohorts.json": val_corpus.cohorts_sha256,
        }
        resume_diffs = {}
        for arm_name in ("snake_base", "snake_harm"):
            rdir = Path(tmp) / arm_name
            rdir.mkdir()
            t1 = VocosV4Trainer(
                arm=arm_name, seed=777, total_steps=6, batch_size=4, scored_frames=64, gan_start=1, gan_ramp_steps=2,
                device=device, manifest_identities=loaded_ids
            )
            m_p, v_p = prepare_run_directory(rdir, None, t1, target_stop=3)
            with m_p.open("a", buffering=1) as mf, v_p.open("a", buffering=1) as vf:
                for _ in range(3):
                    b = val_corpus.sample_batch(4, 64, t1.np_rng, t1.device, t1.g.left_context, t1.g.right_context)
                    t1.train_step(b)
                finalize_run_if_complete(rdir, v_p, mf, vf, t1, val_corpus, target_stop=3, total_steps=6)
            assert has_pin_at_step(rdir, "pilot_000003", 3)

            t2 = VocosV4Trainer(
                arm=arm_name, seed=777, total_steps=6, batch_size=4, scored_frames=64, gan_start=1, gan_ramp_steps=2,
                device=device, manifest_identities=loaded_ids
            )
            prepare_run_directory(rdir, rdir, t2, target_stop=6)
            max_p = 0.0
            for _ in range(3):
                b1 = val_corpus.sample_batch(4, 64, t1.np_rng, t1.device, t1.g.left_context, t1.g.right_context)
                b2 = val_corpus.sample_batch(4, 64, t2.np_rng, t2.device, t2.g.left_context, t2.g.right_context)
                assert b1["ids"] == b2["ids"]
                t1.train_step(b1)
                t2.train_step(b2)
            for p1, p2 in zip(t1.g.parameters(), t2.g.parameters(), strict=True):
                max_p = max(max_p, float((p1 - p2).abs().max().item()))
            assert max_p == 0.0, f"{arm_name} continuation drift: {max_p}"
            resume_diffs[arm_name] = max_p

    return dict(
        tf32_disabled=True,
        deterministic_cuda_enabled=True,
        harm_loss_gt_err=l_id,
        harm_loss_flip_err=l_flip,
        harm_loss_80hz_69shift_err=l_shift80,
        harm_loss_unvoiced_grad_ok=True,
        capped_gap_ci_regression_ok=True,
        harm_loss_pert_val=float(l_pert.item()),
        arm_gen_init_diff=g_diff,
        arm_critic_init_diff=d_diff,
        identical_crops=True,
        resume_param_diffs=resume_diffs,
    )


def check_audit_gate_and_listening(val_corpus: VocosCorpus) -> dict:
    gt = val_corpus.items[0].pcm16[: val_corpus.items[0].frames * HOP_LENGTH].astype(np.float32) / np.float32(32768.0)
    # Sol regressions: 20 seeded 418ms -48dBFS 1218-1538Hz band-limited bursts on val utt 6 -> 0 confirmed events;
    # near-Nyquist 11,015 Hz -42 dBFS -> caught!
    gt6 = val_corpus.items[6].pcm16[: val_corpus.items[6].frames * HOP_LENGTH].astype(np.float64) / 32768.0
    burst_n = int(0.418 * SAMPLE_RATE)
    bf = np.fft.rfftfreq(burst_n, 1.0 / SAMPLE_RATE)
    bp_mask = (bf >= 1218.0) & (bf <= 1538.0)
    bl_total = 0
    for b_seed in range(20):
        raw_b = np.random.default_rng(b_seed).normal(0.0, 1.0, burst_n)
        bp = np.fft.irfft(np.fft.rfft(raw_b) * bp_mask, n=burst_n)
        bp = bp / max(float(np.sqrt(np.mean(bp ** 2))), 1e-12) * (10 ** (-48.0 / 20.0))
        c = gt6.copy()
        c[46848 : 46848 + burst_n] += bp
        bl_total += audit_pair(c, gt6, gt_unit=gt6)["local_100ms"]["confirmed_tonal_events"]
    assert bl_total == 0

    c_nyq10 = gt.astype(np.float64).copy()
    nyq_t = np.arange(int(0.342 * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    c_nyq10[43008 : 43008 + len(nyq_t)] += (10 ** (-42.0 / 20.0)) * np.cos(2.0 * math.pi * 11015.0 * nyq_t)
    nyq_hits = audit_pair(c_nyq10, gt, gt_unit=gt)["local_100ms"]["confirmed_speech_whine"]
    assert nyq_hits >= 1

    # Pilot & final gate + listening smoke
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
        tmp_path = Path(tmp)
        de, df = tmp_path / "arm_e", tmp_path / "arm_f"
        te = VocosV4Trainer(arm="snake_base", seed=11, total_steps=150000, batch_size=2, scored_frames=64, use_bf16=False, device="cpu")
        tf = VocosV4Trainer(arm="snake_harm", seed=11, total_steps=150000, batch_size=2, scored_frames=64, use_bf16=False, device="cpu")
        te.step_count = 30000
        tf.step_count = 30000
        publish(de, te.snapshot(), pin_name="pilot30k")
        publish(df, tf.snapshot(), pin_name="pilot30k")
        dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        pilot_rep = evaluate_pilot_comparison(de / "pilot30k", df / "pilot30k", device=dev_str, expected_step=30000)
        assert pilot_rep["decision"] == "neither_eligible"

        # Duplicate arm role rejected
        dup_rej = False
        try:
            evaluate_pilot_comparison(df / "pilot30k", df / "pilot30k", device=dev_str, expected_step=30000)
        except ValueError:
            dup_rej = True
        assert dup_rej

        # Final gate step check
        te.step_count = 150000
        publish(de, te.snapshot(), pin_name="final150k")
        final_rep = evaluate_final_gate(de / "final150k", device=dev_str, expected_step=150000)
        assert final_rep["passed"] is False

        # Listening smoke + rejection of unapproved & 'both'
        sha = checkpoint_state_sha256(de / "final150k")
        both_rej = False
        try:
            build_pack(de / "final150k", tmp_path / "both_pack", series_choice="both", allow_unapproved_smoke=True)
        except ValueError:
            both_rej = True
        assert both_rej

        pack_dir = tmp_path / "pack_mini"
        build_pack(de / "final150k", pack_dir, use_ema=True, expected_ckpt_sha256=sha, allow_unapproved_smoke=True)
        blind, sealed = pack_dir / "blind_pack", pack_dir / "sealed"
        key = read_json(sealed / "sealed_key.json")
        assert key["arm"] == "snake_base" and key["cohorts_sha256"] == COHORTS_SHA256 and key["mini_sha256"] == MINI_SHA
        for i in range(1, 17):
            with wave.open(str(blind / "vs_mini" / f"{i:02}_A.wav")) as wa, wave.open(str(blind / "vs_mini" / f"{i:02}_B.wav")) as wb:
                assert wa.getparams()[:3] == wb.getparams()[:3] == (1, 2, SAMPLE_RATE) and wa.getnframes() == wb.getnframes() > 0

    return dict(
        bandlimited_20seed_false_positives=bl_total,
        near_nyquist_11015hz_hits=nyq_hits,
        pilot_smoke_decision=pilot_rep["decision"],
        dup_arm_rejected=dup_rej,
        both_series_rejected=both_rej,
        listening_wavs_verified=32,
    )


def run_pilot(train_corpus: VocosCorpus, val_corpus: VocosCorpus, arm: str, steps: int = 100) -> dict:
    trainer = VocosV4Trainer(
        arm=arm, seed=220401, total_steps=150000, batch_size=16, scored_frames=64, gan_start=0, gan_ramp_steps=1, device="cuda:0"
    )
    warm = 20
    timings, dc_norms, nyq_norms = [], [], []
    peak_gb = 0.0
    retry_start = torch.cuda.memory_stats()["num_alloc_retries"]
    for i in range(warm + steps):
        batch = train_corpus.sample_batch(
            16, 64, trainer.np_rng, trainer.device, left_ctx=trainer.g.left_context, right_ctx=trainer.g.right_context
        )
        row = trainer.train_step(batch)
        if i >= warm:
            timings.append(row["step_ms"])
            dc_norms.append(row["head_dc_norm"])
            nyq_norms.append(row["head_nyq_norm"])
            peak_gb = max(peak_gb, row["peak_vram_gb"])
    retries = torch.cuda.memory_stats()["num_alloc_retries"] - retry_start
    t_v = time.monotonic()
    val = trainer.evaluate(val_corpus, use_ema=True)
    term_grads = trainer.measure_in_conv_term_grad_norms(val_corpus)
    val_s = time.monotonic() - t_v
    mean_ms = statistics.mean(timings)
    return dict(
        arm=arm,
        mean_ms=mean_ms,
        median_ms=statistics.median(timings),
        p95_ms=float(np.percentile(timings, 95)),
        peak_vram_gb=peak_gb,
        allocator_retries=retries,
        median_dc_grad_norm=statistics.median(dc_norms),
        median_nyq_grad_norm=statistics.median(nyq_norms),
        in_conv_term_grad_norms=term_grads,
        val_16_s=val_s,
        val_mel_l1=val["val_mel_l1"],
        projected_30k_min=30000 * mean_ms / 60000.0 + 3 * val_s / 60.0,
        projected_150k_min=150000 * mean_ms / 60000.0 + 15 * val_s / 60.0,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=RUNS / "prelaunch")
    p.add_argument("--skip-pilot", action="store_true")
    p.add_argument("--pilot-steps", type=int, default=100)
    args = p.parse_args()

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    print("1/3 check_stft_streaming_and_crops...", flush=True)
    report["stft_streaming_crops"] = check_stft_streaming_and_crops()
    val_corpus = VocosCorpus("validation", preload=True)
    print("2/3 check_parity_harm_loss_and_recovery...", flush=True)
    report["parity_harm_recovery"] = check_parity_harm_loss_and_recovery(val_corpus)
    print("3/3 check_audit_gate_and_listening...", flush=True)
    report["audit_gate_listening"] = check_audit_gate_and_listening(val_corpus)

    if not args.skip_pilot:
        print("Running 100-step RTX 5090 pilots for Arm E (snake_base) and Arm F (snake_harm)...", flush=True)
        train_corpus = VocosCorpus("training", preload=True)
        report["pilot_arm_e"] = run_pilot(train_corpus, val_corpus, "snake_base", steps=args.pilot_steps)
        report["pilot_arm_f"] = run_pilot(train_corpus, val_corpus, "snake_harm", steps=args.pilot_steps)

    out_path = args.out_dir / "verification.json"
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("ALL V4 CHECKS PASSED ->", out_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
