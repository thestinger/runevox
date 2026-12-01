"""Resumable downloader & verifier for curated native 44.1 kHz HiFiTTS-2 donor chapters.

Downloads each chapter from Archive.org (converting http -> https), decodes once at 44,100 Hz mono
via ffmpeg, slices the curated utterances, checks real measured -60 dB bandwidth and loudness,
and writes 44.1 kHz PCM16 WAVs + a per-chapter marker so restarts are 100% idempotent.

Curation manifest schema (derived from HuggingFace `nvidia/hifitts-2` `44khz` manifests, kept outside
Git due to size): English multi-book speakers filtered to `WER <= 3%`, `CER <= 2%`, and measured
`-60 dB` bandwidth `>= 16.5 kHz` (`48` train donors + `8` strictly held-out unseen eval speakers).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.request

import numpy as np
import soundfile as sf

SAMPLE_RATE = 44_100


def measure_bw_khz(wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    n = 4096
    if len(wav) < n:
        return 0.0
    step = max(n // 2, (len(wav) - n) // 16)
    frames = [wav[i : i + n] for i in range(0, len(wav) - n + 1, step)][:20]
    w = np.hanning(n).astype(np.float32)
    psd = np.mean([np.abs(np.fft.rfft(f * w)) ** 2 for f in frames], axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    db = 10.0 * np.log10(psd + 1e-12)
    ref = float(np.percentile(db[(freqs >= 200) & (freqs <= 4000)], 90))
    above = freqs[db >= ref - 60.0]
    return float(above[-1] / 1000.0) if len(above) else 0.0


_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_component(val: str, label: str) -> str:
    if not val or val in (".", "..") or not _SAFE_NAME_RE.match(val):
        raise ValueError(f"Unsafe path component for {label}: {val!r}")
    return val


def process_chapter(ch: dict, out_root: Path, min_bw_khz: float) -> dict:
    root_res = out_root.resolve()
    spk = _safe_component(str(ch["speaker"]), "speaker")
    role = ch["role"]
    stem = _safe_component(Path(ch["chapter_filepath"]).stem, "chapter_stem")
    done_dir = (root_res / "done").resolve()
    if not done_dir.is_relative_to(root_res):
        raise ValueError(f"done_dir escapes out_root: {done_dir}")
    done_dir.mkdir(parents=True, exist_ok=True)
    marker = (done_dir / f"{stem}.json").resolve()
    if not marker.is_relative_to(done_dir):
        raise ValueError(f"Marker path escapes done_dir: {marker}")
    if marker.exists():
        return json.loads(marker.read_text())

    url = ch["url"].replace("http://www.archive.org/", "https://archive.org/").replace("http://archive.org/", "https://archive.org/")
    wav_dir = (root_res / "wavs" / spk).resolve()
    if not wav_dir.is_relative_to(root_res):
        raise ValueError(f"Speaker wav_dir escapes out_root: {wav_dir}")
    wav_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = (root_res / "tmp").resolve()
    if not tmp_dir.is_relative_to(root_res):
        raise ValueError(f"tmp_dir escapes out_root: {tmp_dir}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False, dir=str(tmp_dir)) as tf:
            tmp_mp3 = Path(tf.name)
        last_err = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "runevox-hifitts2-fetch/1.0"})
                with urllib.request.urlopen(req, timeout=180) as r, open(tmp_mp3, "wb") as f:
                    while True:
                        buf = r.read(1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        if last_err is not None:
            return {"stem": stem, "speaker": spk, "ok": False, "error": str(last_err), "records": []}

        # Decode entire chapter once to 44.1 kHz mono float32 raw PCM via ffmpeg
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(tmp_mp3),
            "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "f32le", "pipe:1",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode != 0 or len(res.stdout) < SAMPLE_RATE * 4:
            return {"stem": stem, "speaker": spk, "ok": False, "error": res.stderr.decode(errors="ignore")[:200], "records": []}

        audio = np.frombuffer(res.stdout, dtype=np.float32)
        n_total = len(audio)
        ch_bw = measure_bw_khz(audio)
        if ch_bw < min_bw_khz:
            out = {"stem": stem, "speaker": spk, "ok": True, "skipped_bw": round(ch_bw, 2), "records": []}
            marker.write_text(json.dumps(out))
            return out

        records = []
        for u in ch["utterances"]:
            s0 = int(round(float(u["offset"]) * SAMPLE_RATE))
            s1 = int(round((float(u["offset"]) + float(u["duration"])) * SAMPLE_RATE))
            if s0 < 0 or s1 > n_total or (s1 - s0) < int(1.5 * SAMPLE_RATE):
                continue
            seg = audio[s0:s1]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            peak = float(np.max(np.abs(seg)))
            if rms < 0.005 or peak < 0.02:
                continue
            if peak > 0.99:
                seg = seg * (0.98 / peak)
            uid = _safe_component(Path(u["audio_filepath"]).stem, "utterance_id")
            dst = (wav_dir / f"{uid}.wav").resolve()
            if not dst.is_relative_to(wav_dir):
                raise ValueError(f"WAV path escapes speaker dir: {dst}")
            sf.write(str(dst), seg, SAMPLE_RATE, subtype="PCM_16")
            records.append({
                "id": uid,
                "speaker": spk,
                "role": role,
                "book": u["book"],
                "wav_path": str(dst),
                "duration": round(len(seg) / SAMPLE_RATE, 3),
                "bw_khz": round(ch_bw, 2),
                "text": u["text"],
            })

        out = {"stem": stem, "speaker": spk, "ok": True, "bw_khz": round(ch_bw, 2), "records": records}
        marker.write_text(json.dumps(out))
        return out
    finally:
        if tmp_mp3 is not None and tmp_mp3.exists():
            try:
                tmp_mp3.unlink()
            except OSError:
                pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("/scratch/runevox/datasets/hifitts2/curated_56_donors.json"))
    ap.add_argument("--out-root", type=Path, default=Path("/scratch/runevox/datasets/hifitts2/staged_56"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-bw-khz", type=float, default=16.5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "tmp").mkdir(parents=True, exist_ok=True)

    data = json.loads(args.manifest.read_text())
    chapters = data["chapters"][: args.limit] if args.limit > 0 else data["chapters"]
    print(f"Fetching {len(chapters)} curated HiFiTTS-2 chapters (workers={args.workers}, min_bw={args.min_bw_khz} kHz)...", flush=True)

    t0 = time.time()
    ok_ch = fail_ch = skip_bw_ch = 0
    total_utts = 0
    total_sec = 0.0
    all_records = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_chapter, ch, args.out_root, args.min_bw_khz) for ch in chapters]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            if not r.get("ok"):
                fail_ch += 1
            elif "skipped_bw" in r:
                skip_bw_ch += 1
            else:
                ok_ch += 1
                recs = r.get("records", [])
                total_utts += len(recs)
                total_sec += sum(x["duration"] for x in recs)
                all_records.extend(recs)
            if i % 50 == 0 or i == len(chapters):
                print(
                    f"  [{i:4d}/{len(chapters)}] ok={ok_ch} skip_bw={skip_bw_ch} fail={fail_ch} "
                    f"| utts={total_utts:,} ({total_sec/3600.0:.1f}h) | elapsed={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )

    root_res = args.out_root.resolve()
    meta_path = (root_res / "metadata.jsonl").resolve()
    if not meta_path.is_relative_to(root_res):
        raise ValueError(f"metadata.jsonl escapes out_root: {meta_path}")
    with open(meta_path, "w") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")
    print(f"HIFITTS2_STAGE_DONE: ok={ok_ch} skip_bw={skip_bw_ch} fail={fail_ch} utts={total_utts:,} hours={total_sec/3600.0:.2f}h -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
