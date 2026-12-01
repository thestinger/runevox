"""Studio-Clean 44.1 kHz Multi-Speaker Corpus Preparation for RuneVox v8.4/v8.5.

Replaces amateur HiFi-TTS-2 MP3 donors (`h2_*`) and drops noisy, resonant, or
harshly sibilant Hi-Fi TTS speakers (`12787`, `11614`, `11697`, `6671`, `9136`),
building a 100% CC BY 4.0 studio-grade 44.1 kHz corpus:
  - 5 audited clean Hi-Fi TTS core speakers (curated LibriVox/Project Gutenberg, 3M + 2F):
    `hifi_6097`, `hifi_92`, `hifi_9017`, `hifi_6670`, `hifi_8051` (~160h total)
  - Clean VCTK 0.92 `mic2` (Sennheiser MKH 800 hemi-anechoic 48 kHz studio condenser)
    speakers (`pre-denoise non-zero-frame dynamic-range proxy >= 37 dB`, ~101 train
    speakers incl. `s5` + 6 held-out `unseen_eval`), cleaned via per-speaker 60-clip
    stationary Ephraim-Malah MMSE Wiener de-hissing fit strictly on train/enrollment
    audio at native 48 kHz + exact rational `147/160` resampling to 44.1 kHz.
  - Gentle 45 Hz zero-phase Butterworth HPF + per-speaker active-speech loudness
    normalization to `-20.0 dBFS` (fit strictly on train/enrollment clips, with
    `-1.0 dBFS` peak guard) across EVERY speaker so all voices share identical
    playback loudness while preserving phrase dynamics.
  - Reuses the reviewed v8.3 Stage 2–4 pipeline (Rust phonemizer, stress-capped
    `SIL_PRE` + untrimmed burst-protected Viterbi alignment, fresh GPU F0/RMS tracking).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import butter, resample_poly, sosfiltfilt
import soundfile as sf
import torch

from .prep_multispeaker import (
    measure_bw_khz,
    stage2_phonemize,
    stage3_align_and_refine,
    stage4_track_f0_and_pack,
)
from .source44k import HOP_LENGTH_44K, SAMPLE_RATE_44K

CLEAN_HIFI_SPEAKERS = ("6097", "92", "9017", "6670", "8051")
VCTK_UNSEEN_EVAL = ("p297", "p304", "p268", "p247", "p312", "p345")
TARGET_ACTIVE_RMS_DB = -20.0
PEAK_LIMIT_LIN = float(10.0 ** (-1.0 / 20.0))


def _apply_hpf(wav: np.ndarray, sr: int, cutoff_hz: float = 45.0) -> np.ndarray:
    if len(wav) < 32:
        return wav.astype(np.float32)
    sos = butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, wav.astype(np.float64)).astype(np.float32)


def _measure_active_rms_and_snr(
    wav: np.ndarray,
    hop: int = 512,
    ref_wav: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return `(active_rms_db, snr_proxy_db)` ignoring digital-silence frames (`<= -100 dBFS`).

    When `ref_wav` (e.g. pre-HPF audio) is supplied, frame non-zero eligibility is derived from
    `ref_wav` so high-pass filter ringing into padded digital zeros cannot lower the `p05` floor.
    """
    n_f = len(wav) // hop
    if n_f < 6:
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12))
        return float(20.0 * np.log10(rms + 1e-12)), 0.0
    fr = wav[: n_f * hop].reshape(n_f, hop).astype(np.float64)
    frame_pow = np.mean(fr ** 2, axis=-1)
    if ref_wav is not None and len(ref_wav) >= n_f * hop:
        ref_fr = ref_wav[: n_f * hop].reshape(n_f, hop).astype(np.float64)
        nz = np.mean(ref_fr ** 2, axis=-1) > 1e-10
    else:
        nz = frame_pow > 1e-10  # exclude digital silence (<= -100 dBFS) from noise-floor percentile
    if int(nz.sum()) < 6:
        rms = float(np.sqrt(np.mean(fr ** 2) + 1e-12))
        return float(20.0 * np.log10(rms + 1e-12)), 0.0
    rms_db = 10.0 * np.log10(frame_pow + 1e-12)
    nz_db = rms_db[nz]
    p90 = float(np.percentile(nz_db, 90))
    p05 = float(np.percentile(nz_db, 5))
    act = nz & (rms_db > (p90 - 20.0))
    act_rms = float(np.sqrt(np.mean(fr[act] ** 2) + 1e-12)) if act.any() else float(np.sqrt(np.mean(fr[nz] ** 2) + 1e-12))
    return float(20.0 * np.log10(act_rms + 1e-12)), float(p90 - p05)


def _apply_speaker_gain(wav: np.ndarray, gain_lin: float) -> np.ndarray:
    out = wav.astype(np.float32) * float(gain_lin)
    pk = float(np.max(np.abs(out))) if len(out) > 0 else 0.0
    if pk > PEAK_LIMIT_LIN:
        out = out * (PEAK_LIMIT_LIN / pk)
    return np.ascontiguousarray(out, dtype=np.float32)


def _stft_np(x: np.ndarray, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    pad = n_fft // 2
    xp = np.pad(x.astype(np.float64), (pad, pad), mode="reflect")
    n_f = 1 + (len(xp) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(n_f, n_fft), strides=(xp.strides[0] * hop, xp.strides[0])
    )
    return np.fft.rfft(frames * win[None, :], axis=-1)


def _istft_np(X: np.ndarray, orig_len: int, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    n_f = X.shape[0]
    pad = n_fft // 2
    out_len = (n_f - 1) * hop + n_fft
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    frames = np.fft.irfft(X, n=n_fft, axis=-1) * win[None, :]
    for i in range(n_f):
        s = i * hop
        y[s : s + n_fft] += frames[i]
        wsum[s : s + n_fft] += win * win
    y = y / np.maximum(wsum, 1e-8)
    return y[pad : pad + orig_len].astype(np.float32)


def estimate_vctk_speaker_noise_psd(
    flacs: list[str],
    n_fft: int = 2048,
    hop: int = 512,
    max_clips: int = 60,
) -> tuple[np.ndarray, float]:
    """Estimate smooth stationary studio noise PSD N(f) and pre-denoise median SNR across clips of one VCTK speaker."""
    quiet_psds = []
    snrs = []
    step = max(1, len(flacs) // max_clips)
    for p in flacs[::step][:max_clips]:
        w, sr = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != 48000 or len(w) < n_fft * 2:
            continue
        w_raw = w
        w = _apply_hpf(w_raw, sr, 45.0)
        _, snr = _measure_active_rms_and_snr(w, hop=hop, ref_wav=w_raw)
        snrs.append(snr)
        X = _stft_np(w, n_fft, hop)
        P = X.real ** 2 + X.imag ** 2
        e = P.sum(axis=-1)
        pad = n_fft // 2
        xp_raw = np.pad(w_raw.astype(np.float64), (pad, pad), mode="reflect")
        fr_raw = np.lib.stride_tricks.as_strided(
            xp_raw, shape=(P.shape[0], n_fft), strides=(xp_raw.strides[0] * hop, xp_raw.strides[0])
        )
        nz = (
            (np.mean(fr_raw[:, :pad] ** 2, axis=-1) > 1e-10)
            & (np.mean(fr_raw[:, pad:] ** 2, axis=-1) > 1e-10)
            & (e > 1e-12)
        )
        if int(nz.sum()) < 5:
            continue
        P_nz, e_nz = P[nz], e[nz]
        q_mask = e_nz <= np.percentile(e_nz, 15)
        if q_mask.any():
            quiet_psds.append(np.median(P_nz[q_mask], axis=0))
    if not quiet_psds:
        return np.full((n_fft // 2 + 1,), 1e-12, dtype=np.float64), 0.0
    N_f = np.percentile(np.stack(quiet_psds, axis=0), 65, axis=0)
    ker = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    N_f = np.convolve(np.pad(N_f, 2, mode="edge"), ker, mode="valid")
    return N_f, float(np.median(snrs)) if snrs else 0.0


def mmse_wiener_denoise_48k(
    wav_48k: np.ndarray,
    noise_psd: np.ndarray,
    alpha: float = 0.96,
    oversub: float = 1.6,
    g_min: float = 0.02,
    n_fft: int = 2048,
    hop: int = 512,
) -> np.ndarray:
    """Decision-directed Ephraim-Malah MMSE Wiener filter against exact per-speaker stationary studio noise PSD."""
    w_hp = _apply_hpf(wav_48k, 48000, 45.0)
    X = _stft_np(w_hp, n_fft, hop)
    P = X.real ** 2 + X.imag ** 2
    N = np.maximum(noise_psd * oversub, 1e-16)
    T, F = P.shape
    G = np.zeros((T, F), dtype=np.float64)
    prev_post = np.ones(F, dtype=np.float64)
    prev_G = np.full(F, g_min, dtype=np.float64)
    for t in range(T):
        gamma = P[t] / N
        xi = alpha * (prev_G ** 2) * prev_post + (1.0 - alpha) * np.maximum(gamma - 1.0, 0.0)
        g = np.maximum(xi / (1.0 + xi), g_min)
        G[t] = g
        prev_post = gamma
        prev_G = g
    G_pad = np.pad(G, ((0, 0), (1, 1)), mode="edge")
    G = 0.2 * G_pad[:, :-2] + 0.6 * G_pad[:, 1:-1] + 0.2 * G_pad[:, 2:]
    return _istft_np(X * G, len(wav_48k), n_fft, hop)


def _process_one_vctk_speaker(args: tuple[str, Path, Path, float, bool]) -> tuple[list[dict], dict]:
    spk, vctk_dir, wav_out_root, min_snr, is_unseen = args
    wdir = vctk_dir / "wav48_silence_trimmed" / spk
    tdir = vctk_dir / "txt" / spk
    flacs = sorted(glob.glob(str(wdir / "*_mic2.flac")))
    pairs: list[tuple[str, str, str]] = []
    for fp in flacs:
        base = os.path.basename(fp).replace("_mic2.flac", "")
        tp = tdir / f"{base}.txt"
        if tp.exists():
            txt = tp.read_text(encoding="utf-8", errors="ignore").strip()
            if len(txt) >= 4:
                pairs.append((base, fp, txt))
    if len(pairs) < 150:
        return [], {"speaker": f"vctk_{spk}", "kept": False, "reason": f"too_few_utts({len(pairs)})"}

    # Assign deterministic train/val split BEFORE fitting noise PSD or speaker gain so held-out audio never leaks!
    n_pairs = len(pairs)
    pair_is_val = [(idx >= int(0.85 * n_pairs)) if is_unseen else (idx % 20 == 0) for idx in range(n_pairs)]
    train_flacs = [fp for (_, fp, _), is_v in zip(pairs, pair_is_val, strict=True) if not is_v]
    if len(train_flacs) < 20:
        return [], {"speaker": f"vctk_{spk}", "kept": False, "reason": f"too_few_train({len(train_flacs)})"}

    noise_psd, pre_snr = estimate_vctk_speaker_noise_psd(train_flacs)
    if (not is_unseen) and pre_snr < min_snr:
        return [], {"speaker": f"vctk_{spk}", "kept": False, "reason": f"low_snr_proxy({pre_snr:.1f})", "pre_snr_proxy_db": round(pre_snr, 1)}

    # De-hiss + resample 48k -> 44.1k in memory for this speaker (~400 short clips ~150 MB),
    # then compute exact speaker median active RMS strictly on train/enrollment clips and normalize to -20.0 dBFS!
    cleaned: list[tuple[str, np.ndarray, str, float, bool]] = []
    train_act_rmss: list[float] = []
    for (base, fp, txt), is_val in zip(pairs, pair_is_val, strict=True):
        w, sr = sf.read(fp, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != 48000:
            continue
        dur_s = len(w) / float(sr)
        if dur_s < 1.0 or dur_s > 14.0:
            continue
        w_dn = mmse_wiener_denoise_48k(w, noise_psd)
        w44 = resample_poly(w_dn, 147, 160).astype(np.float32)
        n_frames = len(w44) // HOP_LENGTH_44K
        if n_frames < 24:
            continue
        w44 = np.ascontiguousarray(w44[: n_frames * HOP_LENGTH_44K], dtype=np.float32)
        if not is_val:
            act_db, _ = _measure_active_rms_and_snr(w44, hop=HOP_LENGTH_44K)
            train_act_rmss.append(act_db)
        cleaned.append((base, w44, txt, measure_bw_khz(w44, SAMPLE_RATE_44K), is_val))

    if len(cleaned) < 100 or len(train_act_rmss) < 20:
        return [], {"speaker": f"vctk_{spk}", "kept": False, "reason": f"too_few_valid({len(cleaned)})"}

    med_act_db = float(np.median(train_act_rmss))
    spk_gain = float(10.0 ** ((TARGET_ACTIVE_RMS_DB - med_act_db) / 20.0))

    sdir = wav_out_root / spk
    sdir.mkdir(parents=True, exist_ok=True)
    recs: list[dict] = []
    post_snrs: list[float] = []
    tot_sec = 0.0
    n_tot = len(cleaned)
    role = "unseen_eval" if is_unseen else "donor_train"
    for idx, (base, w44, txt, bw, is_val) in enumerate(cleaned):
        w_norm = _apply_speaker_gain(w44, spk_gain)
        if (not is_val) and idx % max(1, n_tot // 20) == 0:
            _, psnr = _measure_active_rms_and_snr(w_norm, hop=HOP_LENGTH_44K)
            post_snrs.append(psnr)
        n_frames = len(w_norm) // HOP_LENGTH_44K
        wp = sdir / f"vctk_{base}.wav"
        sf.write(str(wp), w_norm, SAMPLE_RATE_44K, subtype="PCM_16")
        tot_sec += n_frames * HOP_LENGTH_44K / float(SAMPLE_RATE_44K)
        recs.append(
            {
                "id": f"vctk_{base}",
                "source": "vctk_092_mic2_wiener",
                "speaker": f"vctk_{spk}",
                "role": role,
                "split": "val" if is_val else "train",
                "book": spk,
                "wav_path": str(wp),
                "frames": int(n_frames),
                "bw_khz": round(float(bw), 2),
                "text": txt,
            }
        )
    stat = {
        "speaker": f"vctk_{spk}",
        "kept": True,
        "role": role,
        "utts": len(recs),
        "hours": round(tot_sec / 3600.0, 2),
        "pre_snr_proxy_db": round(pre_snr, 1),
        "post_snr_proxy_db": round(float(np.median(post_snrs)), 1) if post_snrs else 0.0,
        "orig_act_rms_db": round(med_act_db, 1),
        "applied_gain_db": round(TARGET_ACTIVE_RMS_DB - med_act_db, 1),
    }
    return recs, stat


def _dir_glob_digest(root: Path, patterns: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    if not root.exists():
        return "missing"
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_file():
                st = p.stat()
                rel = str(p.relative_to(root))
                h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()


def stage1_collect_studio_v84(
    out_dir: Path,
    hifi_parquet_dir: Path,
    hifi_6097_cache: Path,
    vctk_dir: Path,
    hifi_max_hours: float = 60.0,
    hifi_min_bw_khz: float = 14.5,
    vctk_min_pre_snr: float = 37.0,
    workers: int = 12,
) -> Path:
    if hifi_max_hours <= 0.0:
        raise ValueError(f"hifi_max_hours must be > 0, got {hifi_max_hours}")
    manifest_path = out_dir / "stage1_manifest.jsonl"
    manifest_meta = manifest_path.with_suffix(".meta.json")
    h6097_stat = hifi_6097_cache.stat() if hifi_6097_cache.exists() else None
    stage1_sig = {
        "source": "stage1_v84",
        "hifi_max_hours": float(hifi_max_hours),
        "hifi_min_bw_khz": float(hifi_min_bw_khz),
        "vctk_min_pre_snr": float(vctk_min_pre_snr),
        "clean_hifi_speakers": list(CLEAN_HIFI_SPEAKERS),
        "vctk_unseen_eval": list(VCTK_UNSEEN_EVAL),
        "hifi_parquet_dir": str(hifi_parquet_dir.resolve()),
        "hifi_parquet_digest": _dir_glob_digest(hifi_parquet_dir, ("*.parquet",)),
        "vctk_dir": str(vctk_dir.resolve()),
        "vctk_digest": _dir_glob_digest(vctk_dir, ("wav48_silence_trimmed/*/*_mic2.flac", "txt/*/*.txt")),
        "hifi_6097_cache": (
            {
                "path": str(hifi_6097_cache.resolve()),
                "size": int(h6097_stat.st_size),
                "mtime_ns": int(h6097_stat.st_mtime_ns),
                "wavs_digest": _dir_glob_digest(hifi_6097_cache.parent, ("*.wav", "*/*.wav")),
            }
            if h6097_stat is not None
            else None
        ),
    }
    if manifest_path.exists() and manifest_path.stat().st_size > 0 and manifest_meta.exists():
        try:
            if json.loads(manifest_meta.read_text()) == stage1_sig:
                print(f"[stage1-v84] reusing existing {manifest_path}", flush=True)
                return manifest_path
        except Exception:
            pass

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Invalidate any prior Stage 1 cache BEFORE mutating output WAVs so an interrupted rebuild can never reuse stale metadata!
    manifest_meta.unlink(missing_ok=True)
    manifest_path.unlink(missing_ok=True)
    hifi_wav_root = out_dir / "hifi_norm_wavs"
    vctk_wav_root = out_dir / "vctk_norm_wavs"
    hifi_wav_root.mkdir(parents=True, exist_ok=True)
    vctk_wav_root.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    audit_rows: list[dict] = []
    max_sec = hifi_max_hours * 3600.0

    # 1a. Audited 5 clean Hi-Fi TTS speakers: hifi_6097 from existing WAV cache (capped at hifi_max_hours on train!)
    print(f"[stage1-v84] normalizing audited clean Hi-Fi TTS core speakers ({len(CLEAN_HIFI_SPEAKERS)} speakers)...", flush=True)
    b6097 = torch.load(hifi_6097_cache, map_location="cpu", weights_only=False)
    r6097_selected: list[dict] = []
    sec_6097_tr = 0.0
    for r in b6097["records"]:
        is_tr = r["split"] == "train"
        dur_s = int(r["frames"]) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K)
        if is_tr and sec_6097_tr >= max_sec:
            continue
        if is_tr:
            sec_6097_tr += dur_s
        r6097_selected.append(r)

    # Estimate 6097 median active RMS strictly on selected train clips (never fall back to held-out val clips!)
    r6097_for_gain = [r for r in r6097_selected if r["split"] == "train"]
    if not r6097_for_gain:
        raise RuntimeError(f"No train clips selected for hifi_6097 in {hifi_6097_cache}")
    act_6097 = []
    step = max(1, len(r6097_for_gain) // 80)
    for r in r6097_for_gain[::step][:80]:
        w, sr = sf.read(r["wav_path"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SAMPLE_RATE_44K:
            continue
        w_raw = w
        w = _apply_hpf(w_raw, sr, 45.0)
        adb, _ = _measure_active_rms_and_snr(w, hop=HOP_LENGTH_44K, ref_wav=w_raw)
        act_6097.append(adb)
    if not act_6097:
        raise RuntimeError(f"No valid 44.1 kHz clips found for hifi_6097 in {hifi_6097_cache}")
    med6097 = float(np.median(act_6097))
    gain6097 = float(10.0 ** ((TARGET_ACTIVE_RMS_DB - med6097) / 20.0))
    dir6097 = hifi_wav_root / "6097"
    dir6097.mkdir(exist_ok=True)

    def _norm_6097_item(r: dict) -> dict | None:
        w, sr = sf.read(r["wav_path"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SAMPLE_RATE_44K:
            return None
        n_frames = min(int(r["frames"]), len(w) // HOP_LENGTH_44K)
        if n_frames < 24:
            return None
        w = _apply_hpf(w[: n_frames * HOP_LENGTH_44K], sr, 45.0)
        w = _apply_speaker_gain(w, gain6097)
        wp = dir6097 / f"hifi_6097_{r['id']}.wav"
        sf.write(str(wp), w, SAMPLE_RATE_44K, subtype="PCM_16")
        return {
            "id": f"hifi_6097_{r['id']}",
            "source": "hifi_tts_norm",
            "speaker": "hifi_6097",
            "role": "core_train",
            "split": "train" if r["split"] == "train" else "val",
            "book": "6097",
            "wav_path": str(wp),
            "frames": int(n_frames),
            "bw_khz": float(r["bw_khz"]),
            "text": r["text"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(_norm_6097_item, r6097_selected):
            if rec is not None:
                records.append(rec)
    del b6097
    h6097_h = sum(r["frames"] for r in records if r["speaker"] == "hifi_6097") * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0
    audit_rows.append({"speaker": "hifi_6097", "kept": True, "role": "core_train", "hours": round(h6097_h, 2), "orig_act_rms_db": round(med6097, 1), "applied_gain_db": round(TARGET_ACTIVE_RMS_DB - med6097, 1)})
    print(f"  [hifi_6097] {h6097_h:.2f}h | orig_act_rms={med6097:.1f} dBFS (gain={TARGET_ACTIVE_RMS_DB-med6097:+.1f} dB)", flush=True)

    # 1b. Other 5 audited clean Hi-Fi TTS speakers from parquet (92, 9017, 9136, 6670, 8051)
    want_hifi = set(CLEAN_HIFI_SPEAKERS) - {"6097"}
    shards = sorted(hifi_parquet_dir.glob("*.parquet"))
    shards = sorted(shards, key=lambda p: (0 if p.name.startswith(("dev.", "test.")) else 1, p.name))

    # Stage HPF clips as lossless 32-bit float WAVs first so HPF overshoot never clips before speaker gain!
    spk_train_sec: dict[str, float] = collections.defaultdict(float)
    spk_cnt: dict[str, int] = collections.defaultdict(int)
    spk_recs: dict[str, list[dict]] = collections.defaultdict(list)
    spk_act_samples: dict[str, list[float]] = collections.defaultdict(list)

    for si, shard in enumerate(shards, 1):
        split_raw = shard.name.split(".")[0]
        is_tr = split_raw == "train"
        if is_tr and len(spk_train_sec) >= len(want_hifi) and all(spk_train_sec[s] >= max_sec for s in want_hifi):
            print(f"  [hifi] all {len(want_hifi)} remaining clean Hi-Fi TTS speakers hit {hifi_max_hours}h cap at shard {si}/{len(shards)}", flush=True)
            break
        tbl = pq.read_table(str(shard))
        spks = tbl["speaker"].to_pylist()
        durs = tbl["duration"].to_pylist()
        for i, (s_raw, dur) in enumerate(zip(spks, durs, strict=True)):
            s = str(s_raw)
            if s not in want_hifi:
                continue
            dur = float(dur)
            if dur < 1.2 or dur > 14.0:
                continue
            if is_tr and spk_train_sec[s] >= max_sec:
                continue
            raw_bytes = tbl["audio"][i].as_py()["bytes"]
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != SAMPLE_RATE_44K:
                continue
            bw = measure_bw_khz(wav, sr)
            if is_tr and bw < hifi_min_bw_khz:
                continue
            n_frames = len(wav) // HOP_LENGTH_44K
            if n_frames < 24:
                continue
            text = str(tbl["text_no_preprocessing"][i].as_py() or tbl["text"][i].as_py() or "").strip()
            if len(text) < 4:
                continue
            w_seg = wav[: n_frames * HOP_LENGTH_44K]
            w_hp = _apply_hpf(w_seg, sr, 45.0)
            if is_tr and len(spk_act_samples[s]) < 120:
                adb, _ = _measure_active_rms_and_snr(w_hp, hop=HOP_LENGTH_44K, ref_wav=w_seg)
                spk_act_samples[s].append(adb)
            spk_cnt[s] += 1
            uid = f"hifi_{s}_{split_raw}_{spk_cnt[s]:05d}"
            sdir = hifi_wav_root / s
            sdir.mkdir(exist_ok=True)
            wp = sdir / f"{uid}.wav"
            sf.write(str(wp), w_hp, SAMPLE_RATE_44K, subtype="FLOAT")
            if is_tr:
                spk_train_sec[s] += n_frames * HOP_LENGTH_44K / float(SAMPLE_RATE_44K)
            spk_recs[s].append(
                {
                    "id": uid,
                    "source": "hifi_tts_norm",
                    "speaker": f"hifi_{s}",
                    "role": "core_train",
                    "split": "train" if is_tr else "val",
                    "book": s,
                    "wav_path": str(wp),
                    "frames": int(n_frames),
                    "bw_khz": round(float(bw), 2),
                    "text": text,
                }
            )

    # Apply exact train-fit per-speaker active-RMS gain and atomically encode final PCM_16 WAVs
    for s in sorted(want_hifi):
        recs_s = spk_recs[s]
        if not recs_s or not spk_act_samples[s]:
            audit_rows.append({"speaker": f"hifi_{s}", "kept": False, "reason": "no_valid_train_utts"})
            continue
        med_db = float(np.median(spk_act_samples[s]))
        gain = float(10.0 ** ((TARGET_ACTIVE_RMS_DB - med_db) / 20.0))

        def _scale_inplace(rec: dict) -> None:
            wp = Path(rec["wav_path"])
            w, sr = sf.read(str(wp), dtype="float32")
            tmp_wp = wp.with_suffix(".wav.tmp")
            sf.write(str(tmp_wp), _apply_speaker_gain(w, gain), sr, subtype="PCM_16", format="WAV")
            tmp_wp.replace(wp)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_scale_inplace, recs_s))
        records.extend(recs_s)
        hrs_s = sum(r["frames"] for r in recs_s) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0
        audit_rows.append({"speaker": f"hifi_{s}", "kept": True, "role": "core_train", "hours": round(hrs_s, 2), "orig_act_rms_db": round(med_db, 1), "applied_gain_db": round(TARGET_ACTIVE_RMS_DB - med_db, 1)})
        print(f"  [hifi_{s}] {hrs_s:.2f}h ({len(recs_s):,} utts) | orig_act_rms={med_db:.1f} dBFS (gain={TARGET_ACTIVE_RMS_DB-med_db:+.1f} dB)", flush=True)

    # 1c. VCTK 0.92 `mic2` studio speakers (all subdirectories, including `s5` and `p###`)
    vctk_spks = sorted(
        d
        for d in os.listdir(vctk_dir / "wav48_silence_trimmed")
        if (not d.startswith(".")) and (vctk_dir / "wav48_silence_trimmed" / d).is_dir()
    )
    unseen_set = set(VCTK_UNSEEN_EVAL)
    print(f"[stage1-v84] cleaning & normalizing {len(vctk_spks)} VCTK 0.92 mic2 speakers (min pre-SNR proxy={vctk_min_pre_snr} dB)...", flush=True)
    jobs = [(spk, vctk_dir, vctk_wav_root, vctk_min_pre_snr, spk in unseen_set) for spk in vctk_spks]
    vctk_kept_tr, vctk_kept_un, vctk_drop = 0, 0, 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for recs_v, st_v in ex.map(_process_one_vctk_speaker, jobs):
            audit_rows.append(st_v)
            if st_v.get("kept"):
                records.extend(recs_v)
                if st_v["role"] == "unseen_eval":
                    vctk_kept_un += 1
                else:
                    vctk_kept_tr += 1
            else:
                vctk_drop += 1

    audit_path = out_dir / "v84_speaker_audit.json"
    tmp_audit = audit_path.with_name(f"{audit_path.name}.{os.getpid()}.tmp")
    tmp_audit.write_text(json.dumps(audit_rows, indent=2) + "\n")
    tmp_audit.replace(audit_path)
    tmp_manifest = manifest_path.with_name(f"{manifest_path.name}.{os.getpid()}.tmp")
    with open(tmp_manifest, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    tmp_manifest.replace(manifest_path)
    tmp_meta = manifest_meta.with_name(f"{manifest_meta.name}.{os.getpid()}.tmp")
    tmp_meta.write_text(json.dumps(stage1_sig, indent=2) + "\n")
    tmp_meta.replace(manifest_meta)

    tot_h = sum(r["frames"] for r in records) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0
    hifi_kept = sum(1 for row in audit_rows if row.get("kept") and row.get("role") == "core_train")
    print(
        f"[stage1-v84] DONE: {len(records):,} utts ({tot_h:.1f}h) | {hifi_kept} HiFi-TTS core + "
        f"{vctk_kept_tr} VCTK train + {vctk_kept_un} VCTK unseen (dropped {vctk_drop} VCTK) "
        f"in {(time.time()-t0)/60:.1f}m -> {manifest_path}",
        flush=True,
    )
    return manifest_path


def main() -> None:
    scratch = Path(os.environ.get("RUNEVOX_SCRATCH", "/scratch/runevox"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=scratch / "datasets/studio_44k_v85")
    ap.add_argument("--hifi-parquet-dir", type=Path, default=scratch / "datasets/hifi_tts/parquet")
    ap.add_argument("--hifi-6097-cache", type=Path, default=scratch / "datasets/hifi_tts/spk_6097/cache_44k.pt")
    ap.add_argument("--vctk-dir", type=Path, default=scratch / "datasets/vctk_092")
    ap.add_argument("--aligner-ckpt", type=Path, default=scratch / "runevox_v8/aligner_stage1_v2.pt")
    ap.add_argument("--hifi-max-hours", type=float, default=60.0)
    ap.add_argument("--vctk-min-pre-snr", type=float, default=37.0)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    m1 = stage1_collect_studio_v84(
        args.out_dir,
        args.hifi_parquet_dir,
        args.hifi_6097_cache,
        args.vctk_dir,
        hifi_max_hours=args.hifi_max_hours,
        vctk_min_pre_snr=args.vctk_min_pre_snr,
        workers=args.workers,
    )
    m2 = stage2_phonemize(args.out_dir, m1)
    m3 = stage3_align_and_refine(args.out_dir, m2, args.aligner_ckpt, dev)
    # Pass a non-existent 6097 cache so Stage 4 extracts fresh GPU F0/voicing/log_rms on the -20 dBFS normalized WAVs!
    stage4_track_f0_and_pack(args.out_dir, m3, args.out_dir / "_no_cached_6097.pt", dev)


if __name__ == "__main__":
    main()
