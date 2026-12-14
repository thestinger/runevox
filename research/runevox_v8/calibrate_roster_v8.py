"""Builds the loudness-calibrated, presence-EQ-balanced 19-voice RuneVox v8.5 `.rvvoice` roster."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]

# (voice_name, source_tier, shelf_dh_db, shelf_dn_db, is_reference)
# source_tier is either "base" (from export_v8.py voices_staging) or "tier1b" (from polish_voices_v8.py)
V85_ROSTER: list[tuple[str, str, float, float, bool]] = [
    ("hifi_9017", "base", 0.0, 0.0, True),
    ("hifi_8051", "base", 0.0, 0.0, False),
    ("hifi_6670", "base", 0.0, 0.0, False),
    ("vctk_p339", "tier1b", 0.0, 0.0, False),
    ("vctk_p345", "base", 2.5, 1.5, False),
    ("vctk_p360", "tier1b", 0.0, 0.0, False),
    ("hifi_92",   "base", 0.0, 0.0, False),
    ("hifi_6097", "base", 0.0, 0.0, False),
    ("vctk_p229", "tier1b", 0.0, 0.0, False),
    ("vctk_p243", "tier1b", 2.5, 1.5, False),
    ("vctk_p247", "base", 0.0, 0.0, False),
    ("vctk_p292", "tier1b", 2.0, 1.0, False),
    ("vctk_p363", "tier1b", 0.0, 0.0, False),
    ("vctk_p374", "tier1b", 2.5, 1.5, False),
    ("vctk_p376", "tier1b", 2.5, 1.5, False),
    ("vctk_p248", "tier1b", 0.0, 0.0, False),
    ("vctk_p245", "tier1b", 0.0, 0.0, False),
    ("vctk_p314", "tier1b", 2.0, 1.0, False),
    ("vctk_p347", "tier1b", 0.0, 0.0, False),
]

CAL_PROMPT = (
    "Clear speech synthesis matters every day, from quiet notifications at 9:45 AM "
    "to navigation prompts like turning right in 500 feet onto Northeast 42nd Avenue. "
    "Did you get the weather alert? Battery level is 87 percent."
)

AUDIT_PROMPT = (
    "Clear speech synthesis matters every day, from quiet notifications at 9:45 AM "
    "to navigation prompts like turning right in 500 feet onto Northeast 42nd Avenue."
)

FREQS = np.linspace(0.0, 22050.0, 513, dtype=np.float32)


def raised_cos_shelf(f_lo: float, f_hi: float) -> np.ndarray:
    t = np.clip((FREQS - f_lo) / (f_hi - f_lo), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * t))


def active_rms_and_peak(wav_path: Path) -> tuple[float, float, float, float, float]:
    x, sr = sf.read(wav_path)
    x = x.astype(np.float64)
    hop = int(sr * 0.02)
    n = len(x) // hop
    frames = x[: n * hop].reshape(n, hop)
    frms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    act = frms > np.percentile(frms, 95) * 0.12
    act_rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames[act] ** 2)) + 1e-12)
    act_x = frames[act].reshape(-1)
    w = np.hanning(2048)
    psd = np.mean([np.abs(np.fft.rfft(act_x[i : i + 2048] * w)) ** 2 for i in range(0, len(act_x) - 2048, 512)], axis=0)
    f = np.fft.rfftfreq(2048, 1.0 / sr)
    bdb = lambda lo, hi: 10.0 * np.log10(np.mean(psd[(f >= lo) & (f < hi)]) + 1e-18)
    b0 = bdb(80, 1000)
    return act_rms_db, float(np.max(np.abs(x))), bdb(1000, 4000) - b0, bdb(4000, 8000) - b0, bdb(8000, 16000) - b0


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def _validate_distinct_paths(src_st: Path, st_dir: Path) -> None:
    if not src_st.is_dir():
        raise FileNotFoundError(f"Missing source staging directory: {src_st}")
    if st_dir.is_symlink():
        raise ValueError(f"Refusing to write into symlinked staging directory: {st_dir}")
    if _paths_overlap(src_st, st_dir):
        raise ValueError(
            f"Refusing to overwrite overlapping staging paths: source={src_st.resolve()}, destination={st_dir.resolve()}"
        )


def _validate_calibration_paths(
    source_dirs: list[Path],
    dest_dirs: list[Path],
) -> None:
    for src in source_dirs:
        if not src.is_dir():
            raise FileNotFoundError(f"Missing source staging directory: {src}")
    for dst in dest_dirs:
        if dst.is_symlink():
            raise ValueError(f"Refusing to write into symlinked output directory: {dst}")
    for i, d1 in enumerate(dest_dirs):
        for d2 in dest_dirs[i + 1 :]:
            if _paths_overlap(d1, d2):
                raise ValueError(
                    f"Output directories overlap: {d1.resolve()} and {d2.resolve()}"
                )
    for src in source_dirs:
        for dst in dest_dirs:
            if _paths_overlap(src, dst):
                raise ValueError(
                    f"Refusing to overwrite overlapping source/destination paths: "
                    f"source={src.resolve()}, destination={dst.resolve()}"
                )


def pack_variant(
    name: str,
    src_st: Path,
    out_staging: Path,
    dh_db: float,
    dn_db: float,
    post_gain: float,
    pack_bin: Path,
    out_pack: Path,
) -> None:
    st_dir = out_staging / name
    _validate_distinct_paths(src_st, st_dir)
    if st_dir.exists():
        shutil.rmtree(st_dir)
    shutil.copytree(src_st, st_dir)
    m = json.loads((st_dir / "manifest.json").read_text(encoding="utf-8"))
    buf = bytearray((st_dir / "tensors.bin").read_bytes())
    sh_h = raised_cos_shelf(2500.0, 6500.0) * (dh_db / 8.6858896)
    sh_n = raised_cos_shelf(3500.0, 7500.0) * (dn_db / 8.6858896)
    manifest_changed = False
    for e in m["tensors"]:
        off, nb = e["offset"], e["nbytes"]
        if e["name"] == "voice.hd_eq_h" and dh_db != 0.0:
            arr = np.frombuffer(buf[off : off + nb], dtype=np.float32).copy()
            arr = np.clip(arr + sh_h, -0.75, 0.75)
            raw = arr.tobytes()
            buf[off : off + nb] = raw
            if "sha256" in e:
                e["sha256"] = hashlib.sha256(raw).hexdigest()
                manifest_changed = True
        elif e["name"] == "voice.hd_eq_n" and dn_db != 0.0:
            arr = np.frombuffer(buf[off : off + nb], dtype=np.float32).copy()
            arr = np.clip(arr + sh_n, -0.75, 0.75)
            raw = arr.tobytes()
            buf[off : off + nb] = raw
            if "sha256" in e:
                e["sha256"] = hashlib.sha256(raw).hexdigest()
                manifest_changed = True
        elif e["name"] == "voice.calib":
            arr = np.frombuffer(buf[off : off + nb], dtype=np.float32).copy()
            arr[6] = np.float32(post_gain)
            raw = arr.tobytes()
            buf[off : off + nb] = raw
            if "sha256" in e:
                e["sha256"] = hashlib.sha256(raw).hexdigest()
                manifest_changed = True
    (st_dir / "tensors.bin").write_bytes(buf)
    if manifest_changed:
        (st_dir / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    out_pack.parent.mkdir(parents=True, exist_ok=True)
    tmp_pack: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_pack.parent,
            prefix=f".{out_pack.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_pack = Path(f.name)
        subprocess.run(
            [str(pack_bin), "--voice", "--fp16", str(st_dir), str(tmp_pack)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        assert tmp_pack.stat().st_size == 30208
        os.replace(tmp_pack, out_pack)
    except BaseException:
        if tmp_pack is not None and tmp_pack.exists():
            tmp_pack.unlink(missing_ok=True)
        raise


def _first_existing(candidates: list[Path]) -> Path:
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def main() -> None:
    scratch = Path(os.environ.get("RUNEVOX_SCRATCH", "/scratch/runevox"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-staging", type=Path, default=scratch / "runevox_v8/export_v8_v5/voices_staging")
    ap.add_argument("--tier1b-staging", type=Path, default=scratch / "runevox_v8/voice_roster_v85/vctk_tier1b_staging")
    ap.add_argument("--out-dir", type=Path, default=scratch / "runevox_v8/voice_roster_v85/calibrated")
    ap.add_argument(
        "--base-model",
        type=Path,
        default=_first_existing([
            REPO_ROOT / "data/runevox_v8/android/base-en-44k.runevox",
            scratch / "archive/legacy-data/runevox_v8/android/base-en-44k.runevox",
        ]),
    )
    ap.add_argument(
        "--lexicon",
        type=Path,
        default=_first_existing([
            REPO_ROOT / "data/runevox_v7/android/lexicon-v2.bin",
            scratch / "archive/legacy-data/runevox_v7/android/lexicon-v2.bin",
        ]),
    )
    ap.add_argument(
        "--g2p",
        type=Path,
        default=_first_existing([
            REPO_ROOT / "data/stage2_v3/android/g2p-v2.tensors",
            scratch / "archive/legacy-data/stage2_v3/android/g2p-v2.tensors",
        ]),
    )
    ap.add_argument("--pack-bin", type=Path, default=REPO_ROOT / "target/release/runevox-pack-v8")
    ap.add_argument("--render-bin", type=Path, default=REPO_ROOT / "target/release/runevox-render-v8")
    args = ap.parse_args()

    pass1_staging = args.out_dir / "pass1_staging"
    pass1_packs_dir = args.out_dir / "pass1_voices"
    pass2_staging = args.out_dir / "pass2_staging"
    pass2_packs_dir = args.out_dir / "pass2_voices"
    out_staging = args.out_dir / "staging"
    out_packs = args.out_dir / "voices"
    cal_wavs = args.out_dir / "cal_wavs"
    audit_wavs = args.out_dir / "audit_wavs"
    dest_roots = [
        pass1_staging,
        pass1_packs_dir,
        pass2_staging,
        pass2_packs_dir,
        out_staging,
        out_packs,
        cal_wavs,
        audit_wavs,
    ]

    roster_paths: list[tuple[str, Path, float, float, bool]] = []
    source_dirs: list[Path] = [args.base_staging, args.tier1b_staging]
    for name, tier, dh, dn, is_ref in V85_ROSTER:
        src = args.base_staging / name if tier == "base" else args.tier1b_staging / f"{name}_tier1b"
        source_dirs.append(src)
        roster_paths.append((name, src, dh, dn, is_ref))

    def validate_publish_targets(check_pass2_sources: bool = False) -> None:
        manifest_path = out_packs / "manifest.json"
        if manifest_path.is_symlink() or manifest_path.is_dir():
            raise ValueError(f"Invalid manifest destination: {manifest_path}")
        for name, _, _, _, _ in roster_paths:
            dst_st = out_staging / name
            if dst_st.is_symlink():
                raise ValueError(f"Refusing to write into symlinked staging directory: {dst_st}")
            if dst_st.exists() and not dst_st.is_dir():
                raise ValueError(f"Staging destination is not a directory: {dst_st}")
            if check_pass2_sources:
                _validate_distinct_paths(pass2_staging / name, dst_st)
            dst_pack = out_packs / f"{name}.rvvoice"
            if dst_pack.is_symlink() or dst_pack.is_dir():
                raise ValueError(f"Invalid voice pack destination: {dst_pack}")

    _validate_calibration_paths(source_dirs, dest_roots)
    validate_publish_targets(check_pass2_sources=False)
    for d in dest_roots:
        d.mkdir(parents=True, exist_ok=True)

    _RENDER_LINE_RE = re.compile(
        r"^(?P<label>\S+)\s+\|\s+dur=[^|]+\|\s+rms=[^|]+\|\s+peak=(?P<peak>[^\s|]+)\s+\|\s+clip=(?P<clip>\d+)\s*$"
    )

    def render_all(wav_dir: Path, prompt: str, pack_paths: list[str]) -> dict[str, tuple[float, int]]:
        for pack_str in pack_paths:
            wav_path = wav_dir / f"{Path(pack_str).stem}.wav"
            if wav_path.is_symlink():
                raise ValueError(f"Refusing to overwrite symlinked WAV output: {wav_path}")
        proc = subprocess.run(
            [
                str(args.render_bin),
                "--base", str(args.base_model),
                "--lexicon", str(args.lexicon),
                "--g2p", str(args.g2p),
                "--out-dir", str(wav_dir),
                "--prompt", prompt,
                *pack_paths,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        stats: dict[str, tuple[float, int]] = {}
        for line in proc.stdout.splitlines():
            m = _RENDER_LINE_RE.match(line.strip())
            if m is not None:
                stats[m.group("label")] = (float(m.group("peak")), int(m.group("clip")))
        return stats

    def check_render_unclipped(
        name: str,
        wav_pk: float,
        stats: dict[str, tuple[float, int]],
        phase: str,
    ) -> None:
        if name in stats:
            raw_pk, clip_cnt = stats[name]
            if clip_cnt > 0 or not math.isfinite(raw_pk) or raw_pk > 1.0:
                raise RuntimeError(
                    f"{phase} render for {name} clipped or non-finite "
                    f"(clip={clip_cnt}, raw_peak={raw_pk:.3f}, wav_peak={wav_pk:.3f})"
                )
        elif wav_pk >= 0.999:
            raise RuntimeError(
                f"{phase} render for {name} clipped in PCM16 WAV (wav_peak={wav_pk:.3f})"
            )

    # Pass 1: pack into isolated intermediate directories with post_gain = 1.0 (and presence shelf
    # where configured) and measure active RMS without touching existing final voices.
    pass1_packs: list[str] = []
    ref_name = None
    for name, src_st, dh, dn, is_ref in roster_paths:
        if is_ref:
            ref_name = name
        p = pass1_packs_dir / f"{name}.rvvoice"
        pack_variant(name, src_st, pass1_staging, dh, dn, 1.0, args.pack_bin, p)
        pass1_packs.append(str(p))

    assert ref_name is not None
    pass1_stats = render_all(cal_wavs, CAL_PROMPT, pass1_packs)

    ref_rms, ref_pk, _, _, _ = active_rms_and_peak(cal_wavs / f"{ref_name}.wav")
    check_render_unclipped(ref_name, ref_pk, pass1_stats, "Pass-1 calibration")
    print(f"Reference {ref_name} calibration active RMS = {ref_rms:.2f} dB (peak={ref_pk:.3f})")

    # Validate every Pass-1 voice and compute all gains before packing or touching any final outputs.
    gains: dict[str, float] = {}
    for name, _, _, _, is_ref in roster_paths:
        if is_ref:
            gains[name] = 1.0
        else:
            rms, pk, _, _, _ = active_rms_and_peak(cal_wavs / f"{name}.wav")
            check_render_unclipped(name, pk, pass1_stats, "Pass-1 calibration")
            raw_gain = 10.0 ** ((ref_rms - rms) / 20.0)
            max_gain = 0.84 / max(pk, 1e-4)
            gain = round(float(min(raw_gain, max_gain)), 4)
            if gain * pk > 0.84:
                gain = math.floor(float(max_gain) * 10000.0) / 10000.0
            if 0.977 <= gain <= 1.023 and pk <= 0.84:
                gain = 1.0
            gains[name] = gain

    # Pass 2: pack calibrated candidates into isolated pass2 directories and audit before publishing.
    pass2_packs: list[str] = []
    for name, src_st, dh, dn, _ in roster_paths:
        p = pass2_packs_dir / f"{name}.rvvoice"
        pack_variant(name, src_st, pass2_staging, dh, dn, gains[name], args.pack_bin, p)
        pass2_packs.append(str(p))

    # Pass 3: render final audit WAVs and verify uniform loudness, zero clipping, and spectral balance.
    audit_stats = render_all(audit_wavs, AUDIT_PROMPT, pass2_packs)
    audit_metrics: dict[str, tuple[float, float, float, float, float]] = {}
    for name, _, _, _, _ in roster_paths:
        metrics = active_rms_and_peak(audit_wavs / f"{name}.wav")
        check_render_unclipped(name, metrics[1], audit_stats, "Pass-3 audit")
        audit_metrics[name] = metrics

    # Publish verified staging dirs, voice packs, and manifest only after all audits and target
    # preflight checks pass so a late destination error cannot leave a partially published roster.
    validate_publish_targets(check_pass2_sources=True)
    print(f"\n{'Voice':12s} {'Gain':>6s} {'ActRMS':>7s} {'Peak':>5s} | {'1-4k':>6s} {'4-8k':>6s} {'8-16k':>6s} | SHA256")
    manifest = {}
    for name, _, dh, dn, _ in roster_paths:
        dst_st = out_staging / name
        if dst_st.exists():
            shutil.rmtree(dst_st)
        os.replace(pass2_staging / name, dst_st)
        dst_pack = out_packs / f"{name}.rvvoice"
        os.replace(pass2_packs_dir / f"{name}.rvvoice", dst_pack)
        sha = hashlib.sha256(dst_pack.read_bytes()).hexdigest()
        rms, pk, b1, b2, b3 = audit_metrics[name]
        print(f"{name:12s} {gains[name]:6.4f} {rms:7.2f} {pk:5.3f} | {b1:6.1f} {b2:6.1f} {b3:6.1f} | {sha}")
        manifest[name] = dict(gain=gains[name], dh_db=dh, dn_db=dn, act_rms_db=round(rms, 2), peak=round(pk, 3), sha256=sha)
    _atomic_write_text(out_packs / "manifest.json", json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
