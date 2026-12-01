"""Build single-series blind A/B listening packs for Stage 1 v4 on the 16 reserved test utterances.

Full Mini reference evaluation invokes the pinned MB-iSTFT-VITS models.py (Apache-2.0;
inherited VITS MIT, Copyright (c) 2021 Jaehyeon Kim) in place under data/mb_istft/upstream.
See root CREDITS for complete licenses and notices.

Blinding invariants:
- Single-series packs ONLY (`vs_mini` or sequential `vs_gt` after Series 1 ballot lock)
- Fresh 128-bit cryptographic per-pack secret seed tag, balanced 8A/8B assignment, permuted order
- Private secret-derived per-item seeds for Full Mini posterior draws (Stage 1 v4 is deterministic)
- Opaque sequential labels (`item_01`..`item_16`) in `blind_pack/manifest.json`
- Answer key, true IDs, seeds, raw float32 renders, and `tonal_audit.json` isolated in `sealed/` (`0o700`)
- Global shared gain min(1, 0.89 / peak), identical truncate PCM16 rounding, A-before-B creation, mtime=0
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import wave

if __package__ != "research.vocos_v4":
    raise RuntimeError("Invoke Stage 1 v4 listen as a package module: python -B -m research.vocos_v4.listen")

import numpy as np
import torch

from research.recurrent.v217_prepare import permutation

from . import data as _data
from .audit import audit_corpus
from .checkpoint import load_checkpoint_with_sha256
from .data import ROOT, file_hash, load_wav_pcm16, read_json
from .features import HOP_LENGTH, SAMPLE_RATE, periodic_hann, slaney_mel_basis, waveform_to_mel
from .model import build_generator

UPSTREAM = ROOT / "data/mb_istft/upstream"
MINI_CKPT = ROOT / "data/mb_istft/mini-istft.pth"
MINI_SHA = "85e47767bf08e4feb1bff09cf75fadc9d70ebfb1951a5247cd4e168c19914c9d"
COHORTS_SHA256 = "106dfba07e38b6554cd348ff4e438ae5a40f733d8f5cc8f9db8d14a1caa5f04f"


def pcm16_truncate(wave_f32: np.ndarray, gain: float) -> bytes:
    x = np.asarray(wave_f32, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite waveform")
    scaled = np.clip(x * np.float32(gain), -1.0, 1.0) * np.float32(32767.0)
    return np.trunc(scaled).astype("<i2").tobytes()


def write_pcm16_wav(path: Path, pcm_bytes: bytes):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        w.writeframes(pcm_bytes)
    os.utime(path, (0, 0))


def _derive_u64(material: str) -> int:
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "little")


def _derive_seed62(material: str) -> int:
    return _derive_u64(material) & ((1 << 62) - 1)


def balanced_labels(series_name: str, seed_tag: str) -> list[str]:
    key = _derive_u64(f"runevox/vocos_v4/listening/v1|series={series_name}|tag={seed_tag}|labels")
    return ["A" if i < 8 else "B" for i in permutation(16, key)]


def item_order(series_name: str, seed_tag: str) -> list[int]:
    key = _derive_u64(f"runevox/vocos_v4/listening/v1|series={series_name}|tag={seed_tag}|order")
    return list(permutation(16, key))


def load_full_mini_cpu():
    if file_hash(MINI_CKPT) != MINI_SHA:
        raise ValueError("Full Mini checkpoint SHA-256 mismatch")
    prev_bc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(UPSTREAM))
    try:
        import models as upstream_models
        from mel_processing import spectrogram_torch
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = prev_bc
    cfg = read_json(UPSTREAM / "configs/ljs_mini_istft_vits.json")
    state = torch.load(MINI_CKPT, weights_only=True, map_location="cpu")["model"]
    model = upstream_models.SynthesizerTrn(state["enc_p.emb.weight"].shape[0], 513, 32, **cfg["model"]).eval()
    model.load_state_dict(state, strict=True)
    for m in model.modules():
        if hasattr(m, "weight_g"):
            torch.nn.utils.remove_weight_norm(m)
    return model, spectrogram_torch


def build_pack(
    checkpoint: Path,
    out_dir: Path,
    series_choice: str = "vs_mini",
    use_ema: bool = True,
    seed_tag: str | None = None,
    expected_ckpt_sha256: str | None = None,
    gate_receipt: Path | None = None,
    allow_unapproved_smoke: bool = False,
):
    if out_dir.exists():
        raise ValueError(f"Output directory already exists: {out_dir}")
    if series_choice not in ("vs_mini", "vs_gt"):
        raise ValueError(f"Single-series packs only ('vs_mini' or 'vs_gt'), got: {series_choice!r}")
    if not allow_unapproved_smoke and not use_ema:
        raise ValueError("Approved blind listening packs require EMA weights")
    secret_tag = secrets.token_hex(16) if seed_tag is None else seed_tag
    selected = (series_choice,)

    cohorts_bytes = (_data.SEAL / "cohorts.json").read_bytes()
    actual_cohorts_sha = hashlib.sha256(cohorts_bytes).hexdigest()
    if actual_cohorts_sha != COHORTS_SHA256:
        raise ValueError(f"Sealed cohorts.json SHA-256 mismatch: {actual_cohorts_sha} != {COHORTS_SHA256}")
    cohorts = json.loads(cohorts_bytes)["reconstruction"]
    if len(cohorts) != 16 or len({r["id"] for r in cohorts}) != 16:
        raise ValueError(f"Expected 16 unique reserved reconstruction items, got {len(cohorts)}")

    state, ckpt_sha = load_checkpoint_with_sha256(checkpoint, verify_code=False)
    arm = state["cfg"]["arm"]
    step = int(state["step"])

    if expected_ckpt_sha256 is not None and ckpt_sha != expected_ckpt_sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {ckpt_sha} != {expected_ckpt_sha256}")

    live_gate_summary = None
    if not allow_unapproved_smoke:
        if gate_receipt is not None:
            rec = read_json(gate_receipt)
            if rec.get("mode") != "final" or rec.get("passed") is not True:
                raise ValueError(f"Gate receipt is not a passing final gate: {gate_receipt}")
            if rec.get("checkpoint_sha256") != ckpt_sha:
                raise ValueError("Checkpoint SHA-256 does not match approved gate receipt")
            if rec.get("arm") != arm or rec.get("step") != step or rec.get("use_ema") != use_ema:
                raise ValueError("Checkpoint metadata (arm/step/use_ema) does not match approved gate receipt")
        from .gate import evaluate_final_gate

        live_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        live_gate = evaluate_final_gate(checkpoint, device=live_dev, expected_step=150000)
        if live_gate["checkpoint_sha256"] != ckpt_sha:
            raise ValueError("Checkpoint changed during live gate verification")
        if not live_gate["passed"]:
            raise ValueError(f"Checkpoint failed live pre-listening objective gate: {live_gate['gate_checks']}")
        live_gate_summary = dict(passed=True, gate_checks=live_gate["gate_checks"], shared_gain=live_gate["shared_gain"])

    torch.set_num_threads(1)
    vocos = build_generator(arm).eval()
    vocos.load_state_dict(state["g_ema"] if use_ema else state["g"], strict=True)
    del state

    need_mini = "vs_mini" in selected
    mini, mini_spec_fn = load_full_mini_cpu() if need_mini else (None, None)
    mel_basis = slaney_mel_basis(device="cpu")
    window = periodic_hann(device="cpu")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp, torch.inference_mode():
        bundle = Path(tmp) / "bundle"
        blind = bundle / "blind_pack"
        sealed = bundle / "sealed"
        blind.mkdir(parents=True)
        sealed.mkdir(mode=0o700)

        sources = []
        for idx, row in enumerate(cohorts):
            wav_path = ROOT / row["wav"]
            if file_hash(wav_path) != row["wav_sha256"]:
                raise ValueError(f"Reserved test WAV hash mismatch: {row['id']}")
            pcm = load_wav_pcm16(wav_path, expected_samples=row["samples"])
            t = row["frames"]
            if len(pcm) // HOP_LENGTH != t:
                raise ValueError(f"Frame mismatch for {row['id']}")
            full_audio = pcm.astype(np.float32) / np.float32(32768.0)
            gt_prefix = full_audio[: t * HOP_LENGTH].copy()
            mel = waveform_to_mel(torch.from_numpy(full_audio), mel_basis=mel_basis, window=window, n_frames=t)
            sources.append((idx, row, full_audio, gt_prefix, mel, t))

        manifest = {}
        sealed_key = dict(
            checkpoint=str(checkpoint),
            checkpoint_sha256=ckpt_sha,
            cohorts_sha256=COHORTS_SHA256,
            gate_receipt=str(gate_receipt) if gate_receipt is not None else None,
            live_gate=live_gate_summary,
            arm=arm,
            step=step,
            use_ema=use_ema,
            secret_seed_tag=secret_tag,
            mini_sha256=MINI_SHA if need_mini else None,
            pcm_rounding="truncate",
            series={},
        )
        tonal_reports = {}

        for series_name in selected:
            (blind / series_name).mkdir()
            (sealed / series_name).mkdir()
            order = item_order(series_name, secret_tag)
            mapping = balanced_labels(series_name, secret_tag)
            ref_name = "full_mini" if series_name == "vs_mini" else "ground_truth"

            vocos_waves, ref_waves, audit_pairs, gt_units, item_meta = [], [], [], [], []
            for pos, src_idx in enumerate(order, 1):
                cohort_idx, row, full_audio, gt_prefix, mel, t = sources[src_idx]
                v_wave = vocos(mel.unsqueeze(0), use_bf16=False)[0, 0].numpy()
                if v_wave.shape != (t * HOP_LENGTH,) or not np.isfinite(v_wave).all():
                    raise ValueError(f"Invalid Stage 1 v4 output for {row['id']}")

                m_seed = None
                if series_name == "vs_mini":
                    m_seed = _derive_seed62(f"runevox/vocos_v4/listening/v1|series={series_name}|tag={secret_tag}|mini|{cohort_idx}")
                    m_spec = mini_spec_fn(torch.from_numpy(full_audio)[None], 1024, SAMPLE_RATE, HOP_LENGTH, 1024, center=False)
                    if m_spec.shape != (1, 513, t):
                        raise ValueError(f"Mini spectrogram shape mismatch for {row['id']}: {tuple(m_spec.shape)}")
                    noise = torch.randn(1, 192, t, generator=torch.Generator().manual_seed(m_seed))
                    mask = torch.ones(1, 1, t)
                    q = mini.enc_q
                    mean, logs = (q.proj(q.enc(q.pre(m_spec) * mask, mask)) * mask).chunk(2, 1)
                    ref_w = mini.dec((mean + noise * logs.exp()) * mask)[0].flatten().numpy()
                    if ref_w.shape != (t * HOP_LENGTH,) or not np.isfinite(ref_w).all():
                        raise ValueError(f"Invalid Mini output for {row['id']}")
                else:
                    ref_w = gt_prefix

                vocos_waves.append(v_wave)
                ref_waves.append(ref_w)
                audit_pairs.append((row["id"], v_wave, gt_prefix))
                gt_units.append(gt_prefix)
                item_meta.append((pos, cohort_idx, row, m_seed))

            tonal_reports[series_name] = audit_corpus(audit_pairs, gt_unit_waves=gt_units)
            series_peak = max(float(np.abs(x).max()) for arr in (vocos_waves, ref_waves) for x in arr)
            series_gain = min(1.0, 0.89 / series_peak)
            manifest[series_name] = [dict(item=pos, label=f"item_{pos:02d}") for pos in range(1, 17)]
            entries = []
            for (pos, cohort_idx, row, m_seed), cand_w, ref_w in zip(item_meta, vocos_waves, ref_waves, strict=True):
                cand_w.astype("<f4", copy=False).tofile(sealed / series_name / f"{pos:02}_candidate.f32")
                ref_w.astype("<f4", copy=False).tofile(sealed / series_name / f"{pos:02}_{ref_name}.f32")
                w_a = cand_w if mapping[pos - 1] == "A" else ref_w
                w_b = cand_w if mapping[pos - 1] == "B" else ref_w
                pcm_a = pcm16_truncate(w_a, series_gain)
                pcm_b = pcm16_truncate(w_b, series_gain)
                pa = blind / series_name / f"{pos:02}_A.wav"
                pb = blind / series_name / f"{pos:02}_B.wav"
                write_pcm16_wav(pa, pcm_a)
                write_pcm16_wav(pb, pcm_b)
                entries.append(
                    dict(
                        item=pos,
                        label=f"item_{pos:02d}",
                        cohort_index=cohort_idx,
                        id=row["id"],
                        prompt=row["text"],
                        candidate=mapping[pos - 1],
                        mini_seed=m_seed,
                        wav_sha256=dict(A=file_hash(pa), B=file_hash(pb)),
                    )
                )
            sealed_key["series"][series_name] = dict(
                reference=ref_name, series_peak=series_peak, series_gain=series_gain, items=entries
            )

        (sealed / "tonal_audit.json").write_text(json.dumps(tonal_reports, indent=2, allow_nan=False) + "\n")
        manifest_path = blind / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        os.utime(manifest_path, (0, 0))
        (sealed / "sealed_key.json").write_text(json.dumps(sealed_key, indent=2) + "\n")
        bundle.rename(out_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--series", choices=("vs_mini", "vs_gt"), default="vs_mini")
    p.add_argument("--seed-tag", type=str, default=None)
    p.add_argument("--expected-ckpt-sha256", type=str, default=None)
    p.add_argument("--gate-receipt", type=Path, required=True)
    args = p.parse_args()
    build_pack(
        args.checkpoint,
        args.out_dir,
        series_choice=args.series,
        use_ema=True,
        seed_tag=args.seed_tag,
        expected_ckpt_sha256=args.expected_ckpt_sha256,
        gate_receipt=args.gate_receipt,
        allow_unapproved_smoke=False,
    )


if __name__ == "__main__":
    main()
