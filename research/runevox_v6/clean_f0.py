"""Spectral harmonic-comb Viterbi octave-error cleaner for LJSpeech 1.1 YIN F0 targets.

Fixes raw YIN 1-octave halving (`66–85 Hz` on female speaker nasals/phrase ends, present in 84.4%
of LJSpeech utterances) and 2x/3x octave-doubling/tripling spikes (`> 420 Hz`) using exact ground-truth
PCM STFT (`n_fft=2048`, `10.77 Hz/bin`) harmonic-vs-half-harmonic scoring + semitone-continuity Viterbi DP.

Never touches frozen `research/stage2_v3/` caches — writes a standalone `/scratch/runevox/runevox_v6/`
`.npz` cache keyed by utterance id.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

if __package__ != "research.runevox_v6":
    raise RuntimeError("Invoke via: ./research/runevox_v6/run.sh clean_f0 ...")

import numpy as np
import torch

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.features import F0_REF_HZ, HOP_LENGTH, SAMPLE_RATE
from research.vocos_v4.data import ROOT, SEAL, load_wav_pcm16

BIN_HZ = float(SAMPLE_RATE) / 2048.0
F0_SPEAKER_LO = 95.0
F0_SPEAKER_HI = 400.0
CLEAN_F0_CACHE_VERSION = 2


def _comb_score(spec_col: np.ndarray, f: float) -> float:
    if f < F0_SPEAKER_LO or f > F0_SPEAKER_HI:
        return -1e9
    n_bins = len(spec_col)
    pos = 0.0
    neg = 0.0
    odd = 0.0
    even = 0.0
    for h in range(1, 7):
        fh = f * h
        if fh > 3500.0:
            break
        b = int(round(fh / BIN_HZ))
        w = 1.0 / (h ** 0.5)
        pk = float(spec_col[max(1, b - 1) : min(n_bins, b + 2)].max())
        pos += w * pk
        if h & 1:
            odd += pk
        else:
            even += pk
        bh = int(round((f * (h - 0.5)) / BIN_HZ))
        if bh >= 2:
            neg += 0.6 * w * float(spec_col[max(1, bh - 1) : min(n_bins, bh + 2)].max())
    if odd < 0.35 * even:
        pos *= 0.45
    return pos - neg


def clean_utterance_f0(
    pcm16: np.ndarray,
    f0_st_raw: np.ndarray,
    voiced_raw: np.ndarray,
    win2048: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return `(f0_st_clean, voiced_clean, n_fixed_frames)` for one utterance."""
    wav = torch.from_numpy(pcm16.astype(np.float32) / 32768.0)
    # Match `stage2_v3/features.py` frame centering (`256*t + 128`) using explicit reflect padding
    # of `(2048 - HOP_LENGTH) // 2 = 896` samples with `center=False`.
    pad = (2048 - HOP_LENGTH) // 2
    wav_pad = torch.nn.functional.pad(wav[None, None, :], (pad, pad), mode="reflect")[0, 0]
    S = torch.stft(wav_pad, 2048, HOP_LENGTH, window=win2048, center=False, return_complex=True).abs().numpy()
    f0_hz = float(F0_REF_HZ) * np.power(2.0, f0_st_raw.astype(np.float64) / 12.0)
    v = voiced_raw.astype(np.float32).copy()
    T = min(len(f0_hz), S.shape[1])

    # Step 1: mark 1-frame voiced dropouts inside voiced spans
    bridged = np.zeros(T, dtype=bool)
    for t in range(1, T - 1):
        if v[t] < 0.5 and v[t - 1] >= 0.5 and v[t + 1] >= 0.5:
            v[t] = 1.0
            bridged[t] = True

    f0_clean = f0_hz.copy()
    n_fixed = int(bridged.sum())

    # Step 2: only run Viterbi DP on voiced islands that contain an out-of-band / bridged / big-jump frame
    t = 0
    while t < T:
        if v[t] < 0.5:
            t += 1
            continue
        t_end = t
        while t_end < T and v[t_end] >= 0.5:
            t_end += 1
        seg = f0_hz[t:t_end]
        has_bridge = bool(bridged[t:t_end].any())
        has_oob = bool(((seg < 115.0) | (seg > 370.0)).any())
        has_jump = bool(len(seg) > 1 and (np.abs(12.0 * np.log2(np.clip(seg[1:], 1e-3, None) / np.clip(seg[:-1], 1e-3, None))) > 5.0).any())
        if not (has_bridge or has_oob or has_jump):
            t = t_end
            continue

        cand_lists: list[list[float]] = []
        for i in range(t, t_end):
            if bridged[i]:
                cands = [110.0 * (2.0 ** (k / 24.0)) for k in range(40)]
            else:
                f = float(f0_hz[i])
                cands = [c for c in (f, f * 2.0, f * 3.0, f * 0.5, f / 3.0) if F0_SPEAKER_LO <= c <= F0_SPEAKER_HI]
                if not cands:
                    cands = [float(np.clip(f, 105.0, 380.0))]
            cand_lists.append(cands)

        L = t_end - t
        dp = [np.array([_comb_score(S[:, t], c) for c in cand_lists[0]], dtype=np.float64)]
        bt = []
        for k in range(1, L):
            prev_dp = dp[-1]
            prev_c = np.array(cand_lists[k - 1], dtype=np.float64)
            cur_c = np.array(cand_lists[k], dtype=np.float64)
            emit = np.array([_comb_score(S[:, t + k], c) for c in cur_c], dtype=np.float64)
            st_diff = np.abs(12.0 * np.log2(cur_c[None, :] / prev_c[:, None]))
            pen = 1.5 * np.maximum(0.0, st_diff - 1.5) ** 1.5
            scores = prev_dp[:, None] - pen
            best_prev = scores.argmax(axis=0)
            dp.append(scores[best_prev, np.arange(len(cur_c))] + emit)
            bt.append(best_prev)

        idx = int(dp[-1].argmax())
        path = [cand_lists[-1][idx]]
        for k in range(L - 2, -1, -1):
            idx = int(bt[k][idx])
            path.append(cand_lists[k][idx])
        path.reverse()
        path_arr = np.array(path, dtype=np.float64)
        changed = np.abs(path_arr - seg) > 1.0
        n_fixed += int((changed & ~bridged[t:t_end]).sum())
        f0_clean[t:t_end] = path_arr
        t = t_end

    f0_st_clean = np.where(
        v >= 0.5,
        12.0 * np.log2(np.clip(f0_clean, 55.0, 550.0) / float(F0_REF_HZ)),
        0.0,
    ).astype(np.float32)
    return f0_st_clean, (v >= 0.5).astype(np.float32), n_fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/scratch/runevox/runevox_v6/clean_f0_cache.npz"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.out.exists() and not args.overwrite:
        with np.load(args.out) as existing:
            ver = int(existing["cache_version"]) if "cache_version" in existing else 1
        if ver == CLEAN_F0_CACHE_VERSION:
            print(f"Cache already exists (version {ver}): {args.out}")
            return
        print(
            f"[clean_f0] existing cache {args.out} has version {ver} != {CLEAN_F0_CACHE_VERSION}; rebuilding",
            flush=True,
        )

    t0 = time.perf_counter()
    corpus = Stage2V3Corpus(full_train=True, device="cpu", verify_wav_hashes=False)
    rows = [json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
    rows_by_id = {r["id"]: r for r in rows}

    win2048 = torch.hann_window(2048)
    out_dict: dict[str, np.ndarray] = {}
    total_frames = 0
    total_fixed = 0
    utts_fixed = 0

    all_items = list(corpus.train_items) + list(corpus.continuity_items)
    for i, u in enumerate(all_items):
        row = rows_by_id[u.id]
        pcm16 = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"])
        f0_st_c, v_c, n_fix = clean_utterance_f0(pcm16, u.f0_st_frame, u.voiced_frame, win2048)
        out_dict[f"{u.id}__f0"] = f0_st_c
        out_dict[f"{u.id}__v"] = v_c
        total_frames += int((u.voiced_frame > 0.5).sum())
        total_fixed += n_fix
        if n_fix > 0:
            utts_fixed += 1
        if (i + 1) % 2000 == 0 or (i + 1) == len(all_items):
            print(
                f"[clean_f0] {i+1:5d}/{len(all_items)} utts_fixed={utts_fixed} "
                f"frames_fixed={total_fixed:,}/{total_frames:,} ({100.0*total_fixed/max(1,total_frames):.2f}%) "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    out_dict["cache_version"] = np.int32(CLEAN_F0_CACHE_VERSION)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out_dict)
    print(f"[clean_f0] saved {len(all_items)} cleaned F0 contours -> {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
