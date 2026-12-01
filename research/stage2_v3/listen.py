"""Build single-series blind A/B text-to-speech listening packs for Stage 2 v3.

In `mode="vs_mini"`, renders the exact native Rust Windowed Full Mini FP32 comparator
(`MiniSynthesizer` / `MiniStream`, fixed seed-42 noise table, pinned Android production assets).
Enforces passing qualification receipt binding (`--qual-json`) for `vs_mini` packs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile

if __package__ != "research.stage2_v3":
    raise RuntimeError("Invoke Stage 2 v3 listen as a package module: python -B -m research.stage2_v3.listen")

import numpy as np
import torch

from research.recurrent.v217_prepare import permutation
from research.vocos_v4.data import ROOT, SEAL, file_hash, read_json
from research.vocos_v4.listen import pcm16_truncate, write_pcm16_wav

from .checkpoint import load_checkpoint_with_sha256
from .data import Stage2V3Corpus
from .features import extract_phone_side_features, is_stress_phone
from .model import Stage2V3Model
from .train import configure_runtime, load_frozen_v4

MINI_ASSETS_DIR = ROOT / "data/mb_istft/native-rust-synthesis-v2/android-assets"
MINI_ASSET_FILES = ("lexicon.bin", "g2p.tensors", "mini-planner.runevox", "mini-renderer.runevox")
MINI_BIN_PATH = ROOT / "target/release/examples/stage2-v2-render-windowed-mini"


def _derive_u64(material: str) -> int:
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "little")


def _derive_seed31(material: str) -> int:
    return _derive_u64(material) & 0x7FFFFFFF


def _ensure_windowed_mini_bin() -> Path:
    if not MINI_BIN_PATH.exists():
        subprocess.run(
            ["cargo", "build", "--release", "--package", "runevox-runtime", "--example", "stage2-v2-render-windowed-mini"],
            cwd=str(ROOT),
            check=True,
        )
    if not MINI_BIN_PATH.exists():
        raise RuntimeError(f"Windowed Full Mini helper binary missing: {MINI_BIN_PATH}")
    return MINI_BIN_PATH


def _render_windowed_mini_batch(texts: list[str], work_dir: Path) -> tuple[list[np.ndarray], dict[str, str]]:
    bin_path = _ensure_windowed_mini_bin()
    asset_paths = [MINI_ASSETS_DIR / name for name in MINI_ASSET_FILES]
    asset_shas = {name: file_hash(p) for name, p in zip(MINI_ASSET_FILES, asset_paths, strict=True)}
    txt_file = work_dir / "mini_texts.txt"
    out_dir = work_dir / "mini_f32"
    txt_file.write_text("\n".join(t.replace("\n", " ") for t in texts) + "\n", encoding="utf-8")
    subprocess.run(
        [str(bin_path), *(str(p) for p in asset_paths), str(txt_file), str(out_dir)],
        cwd=str(ROOT),
        check=True,
    )
    waves = []
    for idx in range(len(texts)):
        w = np.fromfile(out_dir / f"{idx:04d}.f32", dtype="<f4").astype(np.float32, copy=False)
        if len(w) == 0 or not np.isfinite(w).all():
            raise RuntimeError(f"Invalid Windowed Mini waveform for item {idx}")
        waves.append(w)
    return waves, asset_shas


def _load_cohort_cases(cohort: str, limit: int | None = None) -> list[dict]:
    cf = read_json(SEAL / "candidate-frontend.json")
    cases = cf["cases"]
    if cohort == "detail":
        out = [c for c in cases if c["id"].startswith("detail-")]
    elif cohort == "pronunciation":
        out = [c for c in cases if c["id"].startswith("pronunciation-") and c["id"] != "pronunciation-02"]
    elif cohort == "continuity":
        out = [c for c in cases if c["id"].startswith("continuity-")]
    elif cohort == "reconstruction":
        out = [c for c in cases if c["id"].startswith("reconstruction-")]
    elif cohort == "s2_confirm":
        corpus = Stage2V3Corpus(full_train=False, device="cpu", verify_wav_hashes=False)
        out = [dict(id=u.id, text=u.text, phone_ids=u.phones.tolist(), phonemes=None) for u in corpus.confirm_items]
    else:
        raise ValueError(f"Unknown listening cohort: {cohort!r}")
    if limit is not None:
        out = out[:limit]
    if len(out) % 2 != 0:
        raise ValueError(f"Balanced A/B pack requires even item count, got {len(out)}")
    return out


REQUIRED_QUAL_GATES = (
    "vc_low_ge_069",
    "vc_mid_ge_046",
    "dt_all_044_049",
    "rms_within_5pct",
    "harmonic_curvature_le_022",
    "quiet_6_11k_le_2db",
    "zero_confirmed_sustained",
    "zero_pred_clock_sustained",
    "of_pop_clean",
    "e2e_pop_clean",
    "voiced_cov_ge_95pct",
    "voiced_rate_080_125",
    "matched_rms_voiced_080_125",
    "f0_span_080_125",
    "rms_span_080_125",
    "sibilant_p90_080_125",
    "phone_mae_le_250",
    "word_mae_le_500",
    "utt_mape_lt_600",
    "utt_bias_le_100",
)


SAFETY_QUAL_GATES = (
    "vc_low_ge_069",
    "rms_within_5pct",
    "quiet_6_11k_le_2db",
    "zero_confirmed_sustained",
    "zero_pred_clock_sustained",
    "of_pop_clean",
    "e2e_pop_clean",
    "voiced_cov_ge_95pct",
    "voiced_rate_080_125",
    "matched_rms_voiced_080_125",
    "f0_span_080_125",
    "sibilant_p90_080_125",
    "phone_mae_le_250",
    "word_mae_le_500",
)


def _validate_qual_receipt(
    qual_path: Path,
    ckpt_sha: str,
    v4_sha: str,
    is_full_refit: bool,
    pilot_ref_sha: str | None = None,
    allow_unqualified_receipt: bool = False,
) -> tuple[dict, str]:
    q_sha = file_hash(qual_path)
    q = json.loads(qual_path.read_text())
    gates = q.get("diagnostics", {}).get("gates", {})
    if not allow_unqualified_receipt:
        if q.get("qualification_passed") is not True:
            raise ValueError("Refusing to bind failed qualification receipt (qualification_passed != True).")
        missing_or_failed = [g for g in REQUIRED_QUAL_GATES if gates.get(g) is not True]
        if missing_or_failed:
            raise ValueError(f"Qualification receipt missing or failing required gates: {missing_or_failed}")
    else:
        missing_safety = [g for g in SAFETY_QUAL_GATES if gates.get(g) is not True]
        if missing_safety:
            raise ValueError(f"Even with --allow-unqualified-receipt, safety/cleanliness gates failed: {missing_safety}")
    if q.get("mode") != "acoustic":
        raise ValueError(f"Qualification receipt must come from an acoustic checkpoint, got mode={q.get('mode')!r}")
    if q.get("diagnostics_split") != "s2_confirm":
        raise ValueError(
            f"Qualification receipt for vs_mini must be evaluated on 's2_confirm', got {q.get('diagnostics_split')!r}"
        )
    if q.get("v4_checkpoint_sha256") != v4_sha:
        raise ValueError(f"Qualification receipt v4 SHA mismatch: {q.get('v4_checkpoint_sha256')!r} != {v4_sha!r}")
    if not is_full_refit and q.get("checkpoint_sha256") != ckpt_sha:
        raise ValueError(f"Pilot listening requires matching checkpoint_sha256: {q.get('checkpoint_sha256')!r} != {ckpt_sha!r}")
    if is_full_refit:
        if q.get("full_train") is not False:
            raise ValueError("Full-refit listening must bind a verified pilot (full_train=False) qualification receipt.")
        if not pilot_ref_sha or q.get("checkpoint_sha256") != pilot_ref_sha:
            raise ValueError(
                f"Full-refit checkpoint must bind its own verified pilot lineage: "
                f"ckpt.pilot_checkpoint_sha256={pilot_ref_sha!r} vs receipt={q.get('checkpoint_sha256')!r}"
            )
    return q, q_sha


def build_tts_pack(
    checkpoint: Path,
    out_dir: Path,
    cohort: str,
    mode: str,
    qual_json: Path | None = None,
    checkpoint_b: Path | None = None,
    phrase_temp_a: float | None = None,
    plan_temp_a: float | None = None,
    phrase_temp_b: float | None = None,
    plan_temp_b: float | None = None,
    limit: int | None = None,
    seed_tag: str | None = None,
    allow_unqualified_receipt: bool = False,
    device: str = "cuda:0",
):
    if out_dir.exists():
        raise ValueError(f"Output directory already exists: {out_dir}")
    if mode not in ("arms", "vs_mini"):
        raise ValueError(f"Invalid mode: {mode!r}")
    if mode == "vs_mini" and cohort == "s2_confirm":
        raise ValueError("cohort='s2_confirm' is for pilot mode='arms' only.")
    if mode == "vs_mini" and qual_json is None:
        raise ValueError("mode='vs_mini' requires a passing --qual-json qualification receipt.")

    configure_runtime()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    secret_tag = secrets.token_hex(16) if seed_tag is None else seed_tag

    state_a, ckpt_sha_a = load_checkpoint_with_sha256(checkpoint, verify_code=False)
    is_full_a = bool(state_a["cfg"].get("full_train", False))
    ever_seen_a = is_full_a or bool(state_a["cfg"].get("ever_trained_on_dev", False))
    if ever_seen_a and cohort == "s2_confirm":
        raise ValueError("Checkpoint A lineage saw s2_confirm; refusing in-sample listening pack.")

    vocoder, v4_sha = load_frozen_v4(dev)
    trained_v4_a = state_a["cfg"].get("v4_checkpoint_sha256")
    if trained_v4_a is not None and trained_v4_a != v4_sha:
        raise ValueError(f"Checkpoint A trained with v4={trained_v4_a!r}, loaded={v4_sha!r}")
    qual_sha_a = None
    if qual_json is not None:
        q_a, qual_sha_a = _validate_qual_receipt(
            qual_json,
            ckpt_sha_a,
            v4_sha,
            is_full_a,
            pilot_ref_sha=state_a["cfg"].get("pilot_checkpoint_sha256"),
            allow_unqualified_receipt=allow_unqualified_receipt,
        )
        if phrase_temp_a is None:
            phrase_temp_a = float(q_a["phrase_temp"])
        if plan_temp_a is None:
            plan_temp_a = float(q_a["plan_temp"])
    else:
        phrase_temp_a = 0.35 if phrase_temp_a is None else float(phrase_temp_a)
        plan_temp_a = 0.35 if plan_temp_a is None else float(plan_temp_a)

    model_a = Stage2V3Model(planner_dropout=0.0, acoustic_dropout=0.0).to(dev).eval()
    model_a.load_state_dict(state_a["ema"], strict=True)

    model_b = None
    ckpt_sha_b = None
    if mode == "arms":
        if checkpoint_b is not None:
            state_b, ckpt_sha_b = load_checkpoint_with_sha256(checkpoint_b, verify_code=False)
            is_full_b = bool(state_b["cfg"].get("full_train", False))
            ever_seen_b = is_full_b or bool(state_b["cfg"].get("ever_trained_on_dev", False))
            if ever_seen_b and cohort == "s2_confirm":
                raise ValueError("Checkpoint B lineage saw s2_confirm; refusing in-sample listening pack.")
            trained_v4_b = state_b["cfg"].get("v4_checkpoint_sha256")
            if trained_v4_b is not None and trained_v4_b != v4_sha:
                raise ValueError(f"Checkpoint B trained with v4={trained_v4_b!r}, loaded={v4_sha!r}")
            model_b = Stage2V3Model(planner_dropout=0.0, acoustic_dropout=0.0).to(dev).eval()
            model_b.load_state_dict(state_b["ema"], strict=True)
        else:
            model_b = model_a
            ckpt_sha_b = ckpt_sha_a
        phrase_temp_b = 0.35 if phrase_temp_b is None else float(phrase_temp_b)
        plan_temp_b = 0.35 if plan_temp_b is None else float(plan_temp_b)

    cases = _load_cohort_cases(cohort, limit=limit)
    N = len(cases)
    order = list(permutation(N, _derive_u64(f"runevox/stage2_v3/listen|cohort={cohort}|tag={secret_tag}|order")))
    mapping = ["A" if i < (N // 2) else "B" for i in permutation(N, _derive_u64(f"runevox/stage2_v3/listen|cohort={cohort}|tag={secret_tag}|labels"))]

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp, torch.inference_mode():
        tmp_path = Path(tmp)
        bundle = tmp_path / "bundle"
        blind = bundle / "blind_pack" / cohort
        sealed = bundle / "sealed" / cohort
        blind.mkdir(parents=True)
        sealed.mkdir(parents=True, mode=0o700)
        os.chmod(bundle / "sealed", 0o700)

        ordered_cases = [cases[src_idx] for src_idx in order]
        mini_waves = None
        mini_asset_shas = None
        if mode == "vs_mini":
            mini_waves, mini_asset_shas = _render_windowed_mini_batch([c["text"] for c in ordered_cases], tmp_path)

        waves_cand, waves_ref, meta_rows = [], [], []
        for pos, (src_idx, c) in enumerate(zip(order, ordered_cases, strict=True), 1):
            phones = np.asarray(c["phone_ids"], dtype=np.int64)
            side = extract_phone_side_features(phones)
            stress = is_stress_phone(phones)
            sd_plan = _derive_seed31(f"runevox/stage2_v3/listen|tag={secret_tag}|plan|{c['id']}")
            syn_a = model_a.synthesize_utterance(
                phones, side, stress, plan_seed=sd_plan, phrase_temp=phrase_temp_a, plan_temp=plan_temp_a, device=dev
            )
            w_cand = vocoder(syn_a["mel_raw_v4"], use_bf16=False)[0, 0].cpu().numpy().astype(np.float32)

            if mode == "arms":
                syn_b = model_b.synthesize_utterance(
                    phones, side, stress, plan_seed=sd_plan, phrase_temp=phrase_temp_b, plan_temp=plan_temp_b, device=dev
                )
                w_ref = vocoder(syn_b["mel_raw_v4"], use_bf16=False)[0, 0].cpu().numpy().astype(np.float32)
                ref_label = "stage2_v3_arm_b"
            else:
                w_ref = mini_waves[pos - 1]
                ref_label = "windowed_full_mini_fp32"

            waves_cand.append(w_cand)
            waves_ref.append(w_ref)
            meta_rows.append((pos, src_idx, c, sd_plan, ref_label))

        peak = max(float(np.abs(w).max()) for arr in (waves_cand, waves_ref) for w in arr)
        gain = min(1.0, 0.89 / max(peak, 1e-6))

        manifest_items, sealed_items = [], []
        for (pos, src_idx, c, sd_plan, ref_label), wc, wr in zip(meta_rows, waves_cand, waves_ref, strict=True):
            wc.astype("<f4", copy=False).tofile(sealed / f"{pos:02d}_cand.f32")
            wr.astype("<f4", copy=False).tofile(sealed / f"{pos:02d}_ref.f32")
            wa = wc if mapping[pos - 1] == "A" else wr
            wb = wc if mapping[pos - 1] == "B" else wr
            pa = blind / f"{pos:02d}_A.wav"
            pb = blind / f"{pos:02d}_B.wav"
            write_pcm16_wav(pa, pcm16_truncate(wa, gain))
            write_pcm16_wav(pb, pcm16_truncate(wb, gain))
            manifest_items.append(dict(item=pos, label=f"item_{pos:02d}", text=c["text"]))
            sealed_items.append(
                dict(
                    item=pos, id=c["id"], text=c["text"],
                    candidate_arm="stage2_v3", reference_arm=ref_label,
                    candidate_side=mapping[pos - 1],
                    plan_seed=sd_plan,
                    wav_sha256=dict(A=file_hash(pa), B=file_hash(pb)),
                )
            )

        mpath = bundle / "blind_pack" / "manifest.json"
        mpath.write_text(json.dumps({cohort: manifest_items}, indent=2) + "\n")
        os.utime(mpath, (0, 0))
        key_obj = dict(
            checkpoint_a=str(checkpoint),
            checkpoint_a_sha256=ckpt_sha_a,
            qual_json_a=str(qual_json) if qual_json is not None else None,
            qual_json_a_sha256=qual_sha_a,
            allow_unqualified_receipt=bool(allow_unqualified_receipt),
            checkpoint_b=str(checkpoint_b) if checkpoint_b is not None else None,
            checkpoint_b_sha256=ckpt_sha_b,
            v4_checkpoint_sha256=v4_sha,
            windowed_mini_asset_sha256=mini_asset_shas,
            cohort=cohort,
            mode=mode,
            phrase_temp_a=phrase_temp_a,
            plan_temp_a=plan_temp_a,
            phrase_temp_b=phrase_temp_b if mode == "arms" else None,
            plan_temp_b=plan_temp_b if mode == "arms" else None,
            secret_seed_tag=secret_tag,
            series_peak=peak,
            series_gain=gain,
            items=sealed_items,
        )
        (bundle / "sealed" / "sealed_key.json").write_text(json.dumps(key_obj, indent=2) + "\n")
        bundle.rename(out_dir)
    print(f"Built blind Stage 2 v3 TTS pack ({mode}, cohort={cohort}): {N} items -> {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--qual-json", type=Path, default=None, help="Passing qualification receipt (required for vs_mini)")
    p.add_argument("--checkpoint-b", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cohort", choices=("detail", "pronunciation", "continuity", "reconstruction", "s2_confirm"), default="detail")
    p.add_argument("--mode", choices=("arms", "vs_mini"), default="vs_mini")
    p.add_argument("--phrase-temp-a", type=float, default=None)
    p.add_argument("--plan-temp-a", type=float, default=None)
    p.add_argument("--phrase-temp-b", type=float, default=None)
    p.add_argument("--plan-temp-b", type=float, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--allow-unqualified-receipt", action="store_true", help="Allow binding a receipt whose safety/cleanliness/popping gates passed even if heuristic GT-matched thresholds missed")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()
    build_tts_pack(
        checkpoint=args.checkpoint,
        out_dir=args.out_dir,
        cohort=args.cohort,
        mode=args.mode,
        qual_json=args.qual_json,
        checkpoint_b=args.checkpoint_b,
        phrase_temp_a=args.phrase_temp_a,
        plan_temp_a=args.plan_temp_a,
        phrase_temp_b=args.phrase_temp_b,
        plan_temp_b=args.plan_temp_b,
        limit=args.limit,
        allow_unqualified_receipt=args.allow_unqualified_receipt,
        device=args.device,
    )


if __name__ == "__main__":
    main()
