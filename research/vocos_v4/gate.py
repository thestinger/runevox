"""Pre-declared Stage 1 v4 objective gate and 30k Arm E (`snake_base`) vs Arm F (`snake_harm`) decision engine.

Enforces:
- Single shared global gain `min(1.0, 0.89 / global_peak)` applied uniformly to ALL compared waveforms
- Quiet, voicing, and fricative frame masks derived from UNSCALED unit-gain GT (`gt_unit`)
- Deterministic IEEE FP32 / TF32-disabled runtime (`configure_runtime()`)
- Fail-closed loading of BOTH external frozen critics (v1 MPD-2 and independent v219 raw-wave critic)
- Declared arm roles (`snake_base` with `harm_weight==0` vs `snake_harm` with `harm_weight>0`),
  exact steps (`30000` pilot / `150000` final), 150k schedule horizon, and loaded manifest identity
- Anti-gaming selection rule: when both arms pass 30k eligibility, `snake_harm` wins ONLY via a paired
  >= +10% capped `v1_mpd2` gap closure gain over `snake_base` (95% CI excluding zero, no regressions);
  otherwise `snake_base` (zero auxiliary curvature loss) is selected by default.
"""
import argparse
import json
import math
from pathlib import Path
import sys

if __package__ != "research.vocos_v4":
    raise RuntimeError("Invoke Stage 1 v4 gate as a package module: python -B -m research.vocos_v4.gate")

import numpy as np
import torch

from .audit import audit_corpus
from .checkpoint import load_checkpoint_with_sha256
from .data import ROOT, VocosCorpus
from .features import HOP_LENGTH, SAMPLE_RATE, mel_basis_sha256, mel_stats_sha256, ola_consistency_metrics
from .losses import MultiResSpectralLoss
from .model import build_generator
from .train import configure_runtime

V1_FINAL_CKPT = Path("/scratch/runevox/vocos_v1/run-001/final")
V219_FINAL_CKPT = Path("/scratch/runevox/v219/seed-2190001-j1/j1_pass_128")
DEFAULT_EVAL_SEED = 42000

SHARED_RECIPE_KEYS = (
    "seed",
    "total_steps",
    "batch_size",
    "scored_frames",
    "lr_g",
    "lr_d",
    "min_lr_ratio",
    "lr_warmup",
    "lr_hold_until",
    "gan_start",
    "gan_ramp_steps",
    "mel_weight",
    "linear_weight",
    "fm_weight",
    "g_grad_clip",
    "d_grad_clip",
    "ema_decay",
    "use_bf16",
)


class ExternalWaveformCritics:
    """Fail-closed read-only loader for frozen v1 MPD-2 and independent v219 raw-wave critics."""

    def __init__(self, device: str = "cuda:0", v1_ckpt: Path = V1_FINAL_CKPT, v219_ckpt: Path = V219_FINAL_CKPT):
        configure_runtime()
        self.device = torch.device(device)
        if not (v1_ckpt.parent.exists() and (v1_ckpt.parent / "CURRENT").exists()):
            raise FileNotFoundError(f"Required frozen v1 critic checkpoint missing: {v1_ckpt}")
        if not (v219_ckpt.parent.exists() and (v219_ckpt.parent / "CURRENT").exists()):
            raise FileNotFoundError(f"Required frozen v219 critic checkpoint missing: {v219_ckpt}")

        from research.vocos_v1.checkpoint import load_checkpoint as load_v1
        from research.vocos_v1.discriminators import VocosDiscriminators

        st = load_v1(v1_ckpt, verify_code=False)
        d = VocosDiscriminators().eval().to(self.device)
        d.load_state_dict(st["d"], strict=True)
        self.v1_mpd2 = d.mpd.discriminators[0]
        for p in self.v1_mpd2.parameters():
            p.requires_grad_(False)

        from research.v219.checkpoint import read_generation

        prev_bc = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        upstream = ROOT / "data/mb_istft/upstream"
        sys.path.insert(0, str(upstream))
        try:
            import models as upstream_models
        finally:
            sys.path.pop(0)
            sys.dont_write_bytecode = prev_bc
        st219 = read_generation(v219_ckpt)
        mpd = upstream_models.MultiPeriodDiscriminator(False).eval().to(self.device)
        d_weights = {k[2:]: v for k, v in st219["parameters"].items() if k.startswith("d.")}
        mpd.load_state_dict(d_weights, strict=True)
        for p in mpd.parameters():
            p.requires_grad_(False)
        self.v219_mpd = mpd

    @torch.inference_mode()
    def score_waveform(self, wave: np.ndarray, gain: float = 1.0) -> dict:
        x = torch.from_numpy((np.asarray(wave, dtype=np.float32) * np.float32(gain))).to(self.device)[None, None]
        p_pos, _ = self.v1_mpd2(x)
        p_neg, _ = self.v1_mpd2(-x)
        v1_score = float(0.5 * (p_pos.mean().item() + p_neg.mean().item()))

        n = x.shape[-1]
        if n < 8192:
            raise ValueError(f"Validation waveform too short for v219 critic ({n} < 8192)")
        starts = np.linspace(0, n - 8192, num=6, dtype=int)
        vals = []
        for s in starts:
            seg = x[:, :, s : s + 8192]
            y_p, _ = self.v219_mpd.discriminators[1](seg)
            y_n, _ = self.v219_mpd.discriminators[1](-seg)
            vals.append(0.5 * (y_p.mean().item() + y_n.mean().item()))
        return dict(v1_mpd2_pol_avg=v1_score, v219_mpd2_pol_avg=float(np.mean(vals)))


def paired_bootstrap_mean_ci(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 2026) -> dict:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape or len(va) == 0:
        raise ValueError(f"Invalid paired arrays: {va.shape} vs {vb.shape}")
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return dict(
        mean_diff=float(diff.mean()),
        ci95_lo=float(np.percentile(means, 2.5)),
        ci95_hi=float(np.percentile(means, 97.5)),
    )


def paired_bootstrap_capped_gap_ci(
    scores_f: list[float],
    scores_e: list[float],
    gt_scores: list[float],
    v1_scores: list[float],
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    """Paired utterance bootstrap 95% CI for capped(gap_closure(F)) - capped(gap_closure(E)), capping inside each draw."""
    vf = np.asarray(scores_f, dtype=np.float64)
    ve = np.asarray(scores_e, dtype=np.float64)
    vg = np.asarray(gt_scores, dtype=np.float64)
    v1 = np.asarray(v1_scores, dtype=np.float64)
    if not (vf.shape == ve.shape == vg.shape == v1.shape) or len(vf) == 0:
        raise ValueError("Mismatched paired arrays for capped gap closure bootstrap")
    denom_pt = float(vg.mean() - v1.mean())
    if abs(denom_pt) <= 1e-9:
        raise ValueError("Degenerate GT-v1 MPD-2 gap denominator")
    point_diff = min(1.0, float((vf.mean() - v1.mean()) / denom_pt)) - min(1.0, float((ve.mean() - v1.mean()) / denom_pt))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vf), size=(n_boot, len(vf)))
    g_m = vg[idx].mean(axis=1)
    v1_m = v1[idx].mean(axis=1)
    denom = g_m - v1_m
    valid = np.abs(denom) > 1e-9
    if not valid.all():
        denom = np.where(valid, denom, np.copysign(1e-9, denom_pt))
    f_cap = np.minimum(1.0, (vf[idx].mean(axis=1) - v1_m) / denom)
    e_cap = np.minimum(1.0, (ve[idx].mean(axis=1) - v1_m) / denom)
    diffs = f_cap - e_cap
    return dict(
        mean_diff=float(point_diff),
        ci95_lo=float(np.percentile(diffs, 2.5)),
        ci95_hi=float(np.percentile(diffs, 97.5)),
    )


def _verify_loaded_manifest_identity(identities: dict, val_corpus: VocosCorpus, label: str):
    if not isinstance(identities, dict):
        raise ValueError(f"{label} missing checkpoint identities")
    if identities.get("manifest/training-records.jsonl") != val_corpus.records_sha256:
        raise ValueError(f"{label} training-records manifest hash does not match loaded validation corpus")
    if identities.get("manifest/cohorts.json") != val_corpus.cohorts_sha256:
        raise ValueError(f"{label} cohorts.json manifest hash does not match loaded validation corpus")
    if identities.get("mel_basis_100_1024") != mel_basis_sha256(1024, 100):
        raise ValueError(f"{label} mel_basis_100_1024 hash does not match live frontend")
    if identities.get("mel_stats_12483") != mel_stats_sha256():
        raise ValueError(f"{label} mel_stats_12483 hash does not match live model normalization buffers")


@torch.inference_mode()
def _check_model_streaming_parity(model: torch.nn.Module, mel_cpu: torch.Tensor) -> tuple[bool, float | None]:
    m_cpu = model.to("cpu").eval()
    nf = mel_cpu.shape[-1]
    ref = m_cpu(mel_cpu.unsqueeze(0), use_bf16=False)[0, 0]
    if ref.shape != (nf * HOP_LENGTH,) or not torch.isfinite(ref).all():
        return False, None
    max_err = 0.0
    for chunk_sz in (1, 6, 7, 16, 32):
        st = m_cpu.init_stream(device="cpu")
        parts = []
        for pos in range(0, nf, chunk_sz):
            parts.append(m_cpu.stream_chunk(mel_cpu[:, pos : pos + chunk_sz], st))
        parts.append(m_cpu.stream_flush(st))
        got = torch.cat(parts)
        if got.shape != ref.shape or not torch.isfinite(got).all():
            return False, None
        err = float((got - ref).abs().max().item())
        if not math.isfinite(err):
            return False, None
        max_err = max(max_err, err)
    return math.isfinite(max_err) and max_err < 1e-5, max_err


@torch.inference_mode()
def _render_references(val_corpus: VocosCorpus, device: torch.device, v1_ckpt: Path = V1_FINAL_CKPT) -> dict:
    from research.vocos_v1.checkpoint import load_checkpoint as load_v1
    from research.vocos_v1.model import VocosGenerator as V1Gen
    from .listen import load_full_mini_cpu

    gt_waves = [
        utt.pcm16[: utt.frames * HOP_LENGTH].astype(np.float32) / np.float32(32768.0) for utt in val_corpus.items
    ]
    st_v1 = load_v1(v1_ckpt, verify_code=False)
    g_v1 = V1Gen().eval().to(device)
    g_v1.load_state_dict(st_v1["g_ema"], strict=True)
    v1_waves = []
    for i, utt in enumerate(val_corpus.items):
        pred = g_v1(utt.mel.unsqueeze(0).to(device), seeds=DEFAULT_EVAL_SEED + i, frame_offsets=0, use_bf16=False)[0, 0]
        v1_waves.append(pred.cpu().numpy())

    mini, mini_spec_fn = load_full_mini_cpu()
    mini_waves = []
    for i, utt in enumerate(val_corpus.items):
        full_audio = utt.pcm16.astype(np.float32) / np.float32(32768.0)
        t = utt.frames
        m_spec = mini_spec_fn(torch.from_numpy(full_audio)[None], 1024, SAMPLE_RATE, HOP_LENGTH, 1024, center=False)
        noise = torch.randn(1, 192, t, generator=torch.Generator().manual_seed(DEFAULT_EVAL_SEED + i))
        mask = torch.ones(1, 1, t)
        q = mini.enc_q
        mean, logs = (q.proj(q.enc(q.pre(m_spec) * mask, mask)) * mask).chunk(2, 1)
        m_wave = mini.dec((mean + noise * logs.exp()) * mask)[0].flatten().numpy()
        mini_waves.append(m_wave)

    return dict(gt=gt_waves, v1=v1_waves, mini=mini_waves)


@torch.inference_mode()
def _render_v4_candidate(ckpt_path: Path, val_corpus: VocosCorpus, device: torch.device, use_ema: bool = True) -> dict:
    st, ckpt_sha = load_checkpoint_with_sha256(ckpt_path, verify_code=False)
    cfg = st.get("cfg")
    if not isinstance(cfg, dict) or "arm" not in cfg:
        raise ValueError(f"Checkpoint missing valid cfg: {ckpt_path}")
    arm = cfg["arm"]
    model = build_generator(arm).eval().to(device)
    model.load_state_dict(st["g_ema"] if use_ema else st["g"], strict=True)

    waves, ola_list = [], []
    for utt in val_corpus.items:
        mel = utt.mel.unsqueeze(0).to(device)
        spec = model.predict_spectrum(mel, use_bf16=False)
        ola_list.append(ola_consistency_metrics(spec, n_fft=model.n_fft, hop_length=model.hop_length, window=model.window))
        pred = model(mel, use_bf16=False)[0, 0]
        if not torch.isfinite(pred).all():
            raise ValueError(f"Nonfinite candidate render on validation item {utt.id}")
        waves.append(pred.cpu().numpy())

    stream_ok, stream_err = _check_model_streaming_parity(model, val_corpus.items[0].mel)
    return dict(
        checkpoint=str(ckpt_path),
        checkpoint_sha256=ckpt_sha,
        arm=arm,
        step=int(st["step"]),
        use_ema=use_ema,
        cfg=cfg,
        identities=st.get("identities"),
        waves=waves,
        streaming_parity_ok=stream_ok,
        streaming_max_abs_err=stream_err,
        ola_rel_inconsistency=float(np.mean([x["rel_complex_inconsistency"] for x in ola_list])),
        ola_power_ratio_db=float(np.mean([x["interior_power_ratio_db"] for x in ola_list])),
    )


def _scale_waves(waves: list[np.ndarray], gain: float) -> list[np.ndarray]:
    g = np.float32(gain)
    return [np.asarray(w, dtype=np.float32) * g for w in waves]


def _score_system(
    scaled_waves: list[np.ndarray],
    scaled_gt_waves: list[np.ndarray],
    unit_gt_waves: list[np.ndarray],
    val_corpus: VocosCorpus,
    spec_loss: MultiResSpectralLoss,
    critics: ExternalWaveformCritics,
    gt_v1_mpd2: list[float],
    v1_v1_mpd2: list[float],
    gt_v219_mpd2: list[float],
    device: torch.device,
) -> dict:
    mels, lins, v1_scores, v219_dists = [], [], [], []
    with torch.inference_mode():
        for cw, gw, g_v219 in zip(scaled_waves, scaled_gt_waves, gt_v219_mpd2, strict=True):
            lm, ll, _, _ = spec_loss(
                torch.from_numpy(cw).to(device)[None, None], torch.from_numpy(gw).to(device)[None, None]
            )
            mels.append(float(lm))
            lins.append(float(ll))
            sc = critics.score_waveform(cw, gain=1.0)
            v1_scores.append(sc["v1_mpd2_pol_avg"])
            v219_dists.append(abs(sc["v219_mpd2_pol_avg"] - g_v219))

    pairs = [(u.id, cw, gw) for u, cw, gw in zip(val_corpus.items, scaled_waves, scaled_gt_waves, strict=True)]
    audit = audit_corpus(pairs, gt_unit_waves=unit_gt_waves)
    curv_per_utt = [it["harmonic_curvature"]["weighted_err"] for it in audit["items"]]

    gap_denom = float(np.mean(gt_v1_mpd2) - np.mean(v1_v1_mpd2))
    gap_closure = float((np.mean(v1_scores) - np.mean(v1_v1_mpd2)) / gap_denom) if abs(gap_denom) > 1e-9 else float("nan")
    v1_imp_ci = paired_bootstrap_mean_ci(v1_scores, v1_v1_mpd2)

    return dict(
        val_mel_l1=float(np.mean(mels)),
        val_linear=float(np.mean(lins)),
        v1_mpd2_mean=float(np.mean(v1_scores)),
        v1_mpd2_gap_closure=gap_closure,
        v1_mpd2_vs_v1_ci=v1_imp_ci,
        v1_mpd2_per_utt=v1_scores,
        v219_mean_dist_to_gt=float(np.mean(v219_dists)),
        v219_median_dist_to_gt=float(np.median(v219_dists)),
        v219_dist_per_utt=v219_dists,
        curvature_mean=float(np.mean(curv_per_utt)),
        curvature_per_utt=curv_per_utt,
        tonal_summary=audit["summary"],
    )


def _band_6_11k_ok(tonal_summary: dict, limit_db: float) -> bool:
    for fft_key in ("fft_2048", "fft_8192"):
        for sub in ("all", "quiet"):
            entry = tonal_summary[fft_key].get(sub)
            if entry is None or abs(entry["mean_band_6_11k_delta_db"]) > limit_db:
                return False
    return True


def _quiet_grid_ok(tonal_summary: dict, lim_2048: float, lim_8192: float) -> tuple[bool, bool]:
    q2 = tonal_summary["fft_2048"].get("quiet")
    q8 = tonal_summary["fft_8192"].get("quiet")
    ok2 = q2 is not None and all(q2[k] <= lim_2048 for k in ("mean_excess_1378_db", "mean_excess_5512_db", "mean_excess_11025_db"))
    ok8 = q8 is not None and all(q8[k] <= lim_8192 for k in ("mean_excess_1378_db", "mean_excess_5512_db", "mean_excess_11025_db"))
    return ok2, ok8


def _check_pilot_eligibility(scored: dict, mini_ref: dict, streaming_ok: bool) -> dict:
    ts = scored["tonal_summary"]
    l100 = ts["local_100ms"]
    q2_ok, q8_ok = _quiet_grid_ok(ts, lim_2048=4.0, lim_8192=8.0)
    cand_mod_db = ts["low_band_am_2_20hz"]["mean_cand_mod_rms_dbfs"]
    mini_mod_db = mini_ref["tonal_summary"]["low_band_am_2_20hz"]["mean_cand_mod_rms_dbfs"]
    checks = dict(
        streaming_parity_ok=bool(streaming_ok),
        val_mel_le_0300=scored["val_mel_l1"] <= 0.300,
        val_lin_le_1120=scored["val_linear"] <= 1.120,
        v1_mpd2_gap_ge_35pct=scored["v1_mpd2_gap_closure"] >= 0.35,
        curvature_le_0340=scored["curvature_mean"] <= 0.340,
        v219_mean_le_0055=scored["v219_mean_dist_to_gt"] <= 0.055,
        v219_median_le_0050=scored["v219_median_dist_to_gt"] <= 0.050,
        band_6_11k_all_and_quiet_ok=_band_6_11k_ok(ts, 1.5),
        quiet_grid_2048_le_4db=q2_ok,
        quiet_grid_8192_le_8db=q8_ok,
        zero_confirmed_tonal_events=l100["confirmed_tonal_events"] == 0,
        whistles_le_400=l100["total_fricative_whistles_20_80ms"] <= 400,
        low_band_mod_le_mini_plus_3db=cand_mod_db <= mini_mod_db + 3.0,
    )
    return dict(eligible=all(checks.values()), checks=checks)


def evaluate_pilot_comparison(
    arm_e_ckpt: Path,
    arm_f_ckpt: Path,
    device: str = "cuda:0",
    expected_step: int = 30000,
    expected_total_steps: int = 150000,
) -> dict:
    configure_runtime()
    dev = torch.device(device)
    val_corpus = VocosCorpus("validation", preload=True)
    critics = ExternalWaveformCritics(device=device)
    spec_loss = MultiResSpectralLoss().to(dev)

    cand_e = _render_v4_candidate(arm_e_ckpt, val_corpus, dev, use_ema=True)
    cand_f = _render_v4_candidate(arm_f_ckpt, val_corpus, dev, use_ema=True)

    if cand_e["arm"] != "snake_base" or cand_e["cfg"].get("harm_weight") != 0.0:
        raise ValueError(f"Arm E must be 'snake_base' with harm_weight=0.0, got arm={cand_e['arm']!r} harm={cand_e['cfg'].get('harm_weight')}")
    if cand_f["arm"] != "snake_harm" or not (cand_f["cfg"].get("harm_weight", 0.0) > 0.0):
        raise ValueError(f"Arm F must be 'snake_harm' with harm_weight>0.0, got arm={cand_f['arm']!r} harm={cand_f['cfg'].get('harm_weight')}")
    if cand_e["step"] != expected_step or cand_f["step"] != expected_step:
        raise ValueError(f"Pilot checkpoints must be at step {expected_step}: E={cand_e['step']} F={cand_f['step']}")
    for k in SHARED_RECIPE_KEYS:
        if k not in cand_e["cfg"] or k not in cand_f["cfg"] or cand_e["cfg"][k] is None or cand_f["cfg"][k] is None:
            raise ValueError(f"Missing required shared recipe key {k!r}")
        if cand_e["cfg"][k] != cand_f["cfg"][k]:
            raise ValueError(f"Arm recipe mismatch on {k!r}: E={cand_e['cfg'][k]} vs F={cand_f['cfg'][k]}")
    if cand_e["cfg"]["total_steps"] != expected_total_steps:
        raise ValueError(
            f"Pilot checkpoints must share the full {expected_total_steps}-step schedule horizon, "
            f"got total_steps={cand_e['cfg']['total_steps']}"
        )
    _verify_loaded_manifest_identity(cand_e["identities"], val_corpus, "Arm E")
    _verify_loaded_manifest_identity(cand_f["identities"], val_corpus, "Arm F")
    if cand_e["identities"] != cand_f["identities"]:
        raise ValueError("Arm E and Arm F code/manifest identities do not match")

    refs = _render_references(val_corpus, dev)
    all_waves = refs["gt"] + refs["v1"] + refs["mini"] + cand_e["waves"] + cand_f["waves"]
    global_peak = max(float(np.abs(w).max()) for w in all_waves)
    shared_gain = min(1.0, 0.89 / global_peak)

    s_gt = _scale_waves(refs["gt"], shared_gain)
    s_v1 = _scale_waves(refs["v1"], shared_gain)
    s_mini = _scale_waves(refs["mini"], shared_gain)
    s_e = _scale_waves(cand_e["waves"], shared_gain)
    s_f = _scale_waves(cand_f["waves"], shared_gain)

    gt_crit = [critics.score_waveform(w, gain=1.0) for w in s_gt]
    v1_crit = [critics.score_waveform(w, gain=1.0) for w in s_v1]
    gt_v1_mpd2 = [x["v1_mpd2_pol_avg"] for x in gt_crit]
    v1_v1_mpd2 = [x["v1_mpd2_pol_avg"] for x in v1_crit]
    gt_v219_mpd2 = [x["v219_mpd2_pol_avg"] for x in gt_crit]

    ref_v1 = _score_system(s_v1, s_gt, refs["gt"], val_corpus, spec_loss, critics, gt_v1_mpd2, v1_v1_mpd2, gt_v219_mpd2, dev)
    ref_mini = _score_system(s_mini, s_gt, refs["gt"], val_corpus, spec_loss, critics, gt_v1_mpd2, v1_v1_mpd2, gt_v219_mpd2, dev)
    sc_e = _score_system(s_e, s_gt, refs["gt"], val_corpus, spec_loss, critics, gt_v1_mpd2, v1_v1_mpd2, gt_v219_mpd2, dev)
    sc_f = _score_system(s_f, s_gt, refs["gt"], val_corpus, spec_loss, critics, gt_v1_mpd2, v1_v1_mpd2, gt_v219_mpd2, dev)

    elig_e = _check_pilot_eligibility(sc_e, ref_mini, cand_e["streaming_parity_ok"])
    elig_f = _check_pilot_eligibility(sc_f, ref_mini, cand_f["streaming_parity_ok"])

    paired_curv_f_minus_e = paired_bootstrap_mean_ci(sc_f["curvature_per_utt"], sc_e["curvature_per_utt"])
    paired_mpd2_f_minus_e = paired_bootstrap_mean_ci(sc_f["v1_mpd2_per_utt"], sc_e["v1_mpd2_per_utt"])
    paired_capped_gap_f_minus_e = paired_bootstrap_capped_gap_ci(
        sc_f["v1_mpd2_per_utt"], sc_e["v1_mpd2_per_utt"], gt_v1_mpd2, v1_v1_mpd2
    )
    paired_v219_f_minus_e = paired_bootstrap_mean_ci(sc_f["v219_dist_per_utt"], sc_e["v219_dist_per_utt"])

    capped_gap_diff_f_minus_e = paired_capped_gap_f_minus_e["mean_diff"]

    if not elig_e["eligible"] and not elig_f["eligible"]:
        decision = "neither_eligible"
    elif elig_e["eligible"] and not elig_f["eligible"]:
        decision = "arm_e"
    elif elig_f["eligible"] and not elig_e["eligible"]:
        decision = "arm_f"
    else:
        # Anti-gaming rule: Arm F (which trains with L_harm) overtakes Arm E ONLY via a paired
        # >= +10% capped v1_mpd2 gap closure win whose OWN paired bootstrap 95% CI excludes zero.
        f_mpd_win = capped_gap_diff_f_minus_e >= 0.10 and paired_capped_gap_f_minus_e["ci95_lo"] > 0.0
        f_no_regress = (
            paired_curv_f_minus_e["mean_diff"] <= 0.010
            and paired_v219_f_minus_e["mean_diff"] <= 0.010
            and (sc_f["val_mel_l1"] - sc_e["val_mel_l1"]) <= 0.010
        )
        decision = "arm_f" if (f_mpd_win and f_no_regress) else "arm_e"

    return dict(
        mode="pilot",
        step=cand_e["step"],
        shared_gain=shared_gain,
        global_peak=global_peak,
        gt_v1_mpd2_mean=float(np.mean(gt_v1_mpd2)),
        references=dict(v1=ref_v1, full_mini=ref_mini),
        arm_e=dict(
            checkpoint=cand_e["checkpoint"],
            checkpoint_sha256=cand_e["checkpoint_sha256"],
            arm=cand_e["arm"],
            harm_weight=cand_e["cfg"]["harm_weight"],
            streaming_max_abs_err=cand_e["streaming_max_abs_err"],
            ola_rel_inconsistency=cand_e["ola_rel_inconsistency"],
            ola_power_ratio_db=cand_e["ola_power_ratio_db"],
            eligibility=elig_e,
            metrics=sc_e,
        ),
        arm_f=dict(
            checkpoint=cand_f["checkpoint"],
            checkpoint_sha256=cand_f["checkpoint_sha256"],
            arm=cand_f["arm"],
            harm_weight=cand_f["cfg"]["harm_weight"],
            streaming_max_abs_err=cand_f["streaming_max_abs_err"],
            ola_rel_inconsistency=cand_f["ola_rel_inconsistency"],
            ola_power_ratio_db=cand_f["ola_power_ratio_db"],
            eligibility=elig_f,
            metrics=sc_f,
        ),
        paired_f_minus_e=dict(
            curvature=paired_curv_f_minus_e,
            v1_mpd2=paired_mpd2_f_minus_e,
            capped_v1_mpd2_gap_closure=paired_capped_gap_f_minus_e,
            capped_v1_mpd2_gap_closure_diff=capped_gap_diff_f_minus_e,
            v219_mean_dist=paired_v219_f_minus_e,
            val_mel_l1_diff=float(sc_f["val_mel_l1"] - sc_e["val_mel_l1"]),
        ),
        decision=decision,
    )


def evaluate_final_gate(ckpt_path: Path, device: str = "cuda:0", expected_step: int = 150000) -> dict:
    configure_runtime()
    dev = torch.device(device)
    val_corpus = VocosCorpus("validation", preload=True)
    critics = ExternalWaveformCritics(device=device)
    spec_loss = MultiResSpectralLoss().to(dev)

    cand = _render_v4_candidate(ckpt_path, val_corpus, dev, use_ema=True)
    if cand["arm"] not in ("snake_base", "snake_harm"):
        raise ValueError(f"Unsupported Stage 1 v4 arm for final gate: {cand['arm']!r}")
    if cand["step"] != expected_step:
        raise ValueError(f"Final gate requires step {expected_step}, got step {cand['step']}")
    for k in SHARED_RECIPE_KEYS:
        if k not in cand["cfg"] or cand["cfg"][k] is None:
            raise ValueError(f"Final checkpoint missing required recipe key {k!r}")
    if cand["cfg"]["total_steps"] != expected_step:
        raise ValueError(f"Final checkpoint total_steps={cand['cfg']['total_steps']} != {expected_step}")
    _verify_loaded_manifest_identity(cand["identities"], val_corpus, "Final candidate")

    refs = _render_references(val_corpus, dev)
    all_waves = refs["gt"] + refs["v1"] + refs["mini"] + cand["waves"]
    global_peak = max(float(np.abs(w).max()) for w in all_waves)
    shared_gain = min(1.0, 0.89 / global_peak)

    s_gt = _scale_waves(refs["gt"], shared_gain)
    s_v1 = _scale_waves(refs["v1"], shared_gain)
    s_mini = _scale_waves(refs["mini"], shared_gain)
    s_cand = _scale_waves(cand["waves"], shared_gain)

    gt_crit = [critics.score_waveform(w, gain=1.0) for w in s_gt]
    v1_crit = [critics.score_waveform(w, gain=1.0) for w in s_v1]
    gt_v1_mpd2 = [x["v1_mpd2_pol_avg"] for x in gt_crit]
    v1_v1_mpd2 = [x["v1_mpd2_pol_avg"] for x in v1_crit]
    gt_v219_mpd2 = [x["v219_mpd2_pol_avg"] for x in gt_crit]

    ref_v1 = _score_system(s_v1, s_gt, refs["gt"], val_corpus, spec_loss, critics, gt_v1_mpd2, v1_v1_mpd2, gt_v219_mpd2, dev)
    ref_mini = _score_system(s_mini, s_gt, refs["gt"], val_corpus, spec_loss, critics, gt_v1_mpd2, v1_v1_mpd2, gt_v219_mpd2, dev)
    sc = _score_system(s_cand, s_gt, refs["gt"], val_corpus, spec_loss, critics, gt_v1_mpd2, v1_v1_mpd2, gt_v219_mpd2, dev)

    ts = sc["tonal_summary"]
    l100 = ts["local_100ms"]
    q2_ok, q8_ok = _quiet_grid_ok(ts, lim_2048=3.0, lim_8192=6.0)
    cand_mod_db = ts["low_band_am_2_20hz"]["mean_cand_mod_rms_dbfs"]
    mini_mod_db = ref_mini["tonal_summary"]["low_band_am_2_20hz"]["mean_cand_mod_rms_dbfs"]
    gap_denom = float(np.mean(gt_v1_mpd2) - np.mean(v1_v1_mpd2))
    pos_v1_ci = sc["v1_mpd2_vs_v1_ci"]["ci95_lo"] > 0.0 if gap_denom > 0 else sc["v1_mpd2_vs_v1_ci"]["ci95_hi"] < 0.0

    gate_checks = dict(
        streaming_parity_ok=bool(cand["streaming_parity_ok"]),
        val_mel_le_0250=sc["val_mel_l1"] <= 0.250,
        val_lin_le_1070=sc["val_linear"] <= 1.070,
        v1_mpd2_gap_ge_80pct=sc["v1_mpd2_gap_closure"] >= 0.80,
        v1_mpd2_positive_ci=pos_v1_ci,
        curvature_le_0280=sc["curvature_mean"] <= 0.280,
        v219_mean_le_0045=sc["v219_mean_dist_to_gt"] <= 0.045,
        v219_median_le_0040=sc["v219_median_dist_to_gt"] <= 0.040,
        band_6_11k_all_and_quiet_ok=_band_6_11k_ok(ts, 1.0),
        quiet_grid_2048_le_3db=q2_ok,
        quiet_grid_8192_le_6db=q8_ok,
        zero_confirmed_tonal_events=l100["confirmed_tonal_events"] == 0,
        whistles_le_250=l100["total_fricative_whistles_20_80ms"] <= 250,
        low_band_mod_le_mini_plus_3db=cand_mod_db <= mini_mod_db + 3.0,
    )
    passed = all(gate_checks.values())

    return dict(
        mode="final",
        checkpoint=cand["checkpoint"],
        checkpoint_sha256=cand["checkpoint_sha256"],
        arm=cand["arm"],
        harm_weight=cand["cfg"]["harm_weight"],
        step=cand["step"],
        use_ema=cand["use_ema"],
        identities=cand["identities"],
        shared_gain=shared_gain,
        global_peak=global_peak,
        gt_v1_mpd2_mean=float(np.mean(gt_v1_mpd2)),
        references=dict(v1=ref_v1, full_mini=ref_mini),
        candidate=dict(
            streaming_max_abs_err=cand["streaming_max_abs_err"],
            ola_rel_inconsistency=cand["ola_rel_inconsistency"],
            ola_power_ratio_db=cand["ola_power_ratio_db"],
            metrics=sc,
        ),
        gate_checks=gate_checks,
        passed=passed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("pilot", "final"), required=True)
    p.add_argument("--arm-e", type=Path)
    p.add_argument("--arm-f", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--expected-step", type=int, default=None)
    p.add_argument("--expected-total-steps", type=int, default=150000)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.mode == "pilot":
        if not args.arm_e or not args.arm_f:
            raise ValueError("--mode pilot requires --arm-e and --arm-f")
        step = 30000 if args.expected_step is None else args.expected_step
        report = evaluate_pilot_comparison(
            args.arm_e, args.arm_f, device=device, expected_step=step, expected_total_steps=args.expected_total_steps
        )
    else:
        if not args.checkpoint:
            raise ValueError("--mode final requires --checkpoint")
        step = 150000 if args.expected_step is None else args.expected_step
        report = evaluate_final_gate(args.checkpoint, device=device, expected_step=step)

    txt = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
