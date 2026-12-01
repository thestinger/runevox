"""Extract and cache one native 44.1 kHz HiFi-TTS speaker from local HF parquets for Phase 3 head bakeoff.

Computes per utterance:
- Native 44,100 Hz PCM16 WAV trimmed to exact multiple of 512 samples (`HOP_LENGTH_44K`).
- Measured `-60 dB` high-frequency bandwidth (drops utterances below `--min-bw-khz`, default 16.0 kHz).
- Clean v7 F0, hard voicing, soft voicing, confidence, and log-RMS via `ComplementaryViterbiTracker`
  run on a delay-compensated polyphase-decimated 22,050 Hz copy (`256t+128 == 512t+256` exact lattice).
- Full-band `128`-bin Slaney log-Mel (`0..22,050 Hz`, `n_fft=2048, hop=512`, `86.13 Hz` frame clock).
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn.functional as F

from research.runevox_v7.track_f0 import ComplementaryViterbiTracker
from research.vocos_v4.features import MEL_FLOOR, periodic_hann

from .losses44k import slaney_mel_basis_44k
from .source44k import HOP_LENGTH_44K, SAMPLE_RATE_44K


def measure_bw_khz(wav: np.ndarray, sr: int = SAMPLE_RATE_44K) -> float:
    nfft = 2048
    hop = 1024
    if len(wav) < nfft:
        return 0.0
    win = np.hanning(nfft).astype(np.float32)
    frames = [np.abs(np.fft.rfft(wav[j : j + nfft] * win)) ** 2 for j in range(0, len(wav) - nfft, hop)]
    if not frames:
        return 0.0
    psd = np.mean(frames, axis=0)
    db = 10.0 * np.log10(psd / (float(np.max(psd)) + 1e-18) + 1e-18)
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr))
    above = freqs[db > -60.0]
    return float(above[-1]) / 1000.0 if len(above) else 0.0


@torch.inference_mode()
def extract_mel128_44k(wav_t: torch.Tensor, win2048: torch.Tensor, basis128: torch.Tensor, n_frames: int) -> np.ndarray:
    pad = (2048 - HOP_LENGTH_44K) // 2
    wp = F.pad(wav_t[None, None, :], (pad, pad), mode="reflect")[0, 0]
    sp = torch.stft(wp, 2048, hop_length=HOP_LENGTH_44K, win_length=2048, window=win2048, center=False, return_complex=True)
    mag = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12)
    mel = torch.matmul(basis128, mag).clamp_min(MEL_FLOOR).log()[:, :n_frames]
    return mel.cpu().numpy().astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", type=str, default="6097")
    ap.add_argument("--parquet-dir", type=Path, default=Path("/scratch/runevox/datasets/hifi_tts/parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/runevox/datasets/hifi_tts/spk_6097"))
    ap.add_argument("--min-dur", type=float, default=1.2)
    ap.add_argument("--max-dur", type=float, default=14.0)
    ap.add_argument("--min-bw-khz", type=float, default=16.0)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = args.out_dir
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tracker = ComplementaryViterbiTracker(device=dev)
    win2048 = periodic_hann(2048, dtype=torch.float32).to(dev)
    basis128 = slaney_mel_basis_44k(2048, 128).to(dev)

    shard_groups = [
        ("train", sorted(args.parquet_dir.glob("train.clean-*.parquet"))),
        ("dev", sorted(args.parquet_dir.glob("dev.clean*.parquet"))),
        ("test", sorted(args.parquet_dir.glob("test.clean*.parquet"))),
    ]

    records = []
    dropped_bw = 0
    dropped_dur = 0
    bws = []
    mel_sum = np.zeros(128, dtype=np.float64)
    mel_sq = np.zeros(128, dtype=np.float64)
    mel_cnt = 0

    for split, shards in shard_groups:
        for shard in shards:
            tbl = pq.read_table(str(shard))
            spk_col = tbl["speaker"].to_pylist()
            for i, s in enumerate(spk_col):
                if str(s) != args.speaker:
                    continue
                dur = float(tbl["duration"][i].as_py())
                if dur < args.min_dur or dur > args.max_dur:
                    dropped_dur += 1
                    continue
                raw_bytes = tbl["audio"][i].as_py()["bytes"]
                wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != SAMPLE_RATE_44K:
                    continue
                bw = measure_bw_khz(wav, sr)
                bws.append(bw)
                if split == "train" and bw < args.min_bw_khz:
                    dropped_bw += 1
                    continue

                n_frames = len(wav) // HOP_LENGTH_44K
                if n_frames < 24:
                    dropped_dur += 1
                    continue
                wav_trim = np.ascontiguousarray(wav[: n_frames * HOP_LENGTH_44K], dtype=np.float32)
                # Delay-compensated exact 2:1 polyphase decimation to 22,050 Hz -> exact 256t+128 lattice
                wav22 = resample_poly(wav_trim, 1, 2).astype(np.float32)[: n_frames * 256]

                f0_st, voiced, _, conf, log_rms = tracker.track_utterance(wav22, n_frames)
                mel128 = extract_mel128_44k(torch.from_numpy(wav_trim).to(dev), win2048, basis128, n_frames)

                uid = f"{args.speaker}_{split}_{len(records):05d}"
                wav_path = wav_dir / f"{uid}.wav"
                sf.write(str(wav_path), wav_trim, SAMPLE_RATE_44K, subtype="PCM_16")

                if split == "train":
                    mf = mel128.astype(np.float64)
                    mel_sum += mf.sum(axis=1)
                    mel_sq += (mf * mf).sum(axis=1)
                    mel_cnt += mf.shape[1]

                text = str(tbl["text_no_preprocessing"][i].as_py() or tbl["text"][i].as_py())
                records.append(
                    dict(
                        id=uid,
                        split=split,
                        text=text,
                        wav_path=str(wav_path),
                        frames=int(n_frames),
                        bw_khz=round(bw, 2),
                        mel128=mel128,
                        f0_st=f0_st.astype(np.float16),
                        voiced=voiced.astype(np.bool_),
                        conf=conf.astype(np.float16),
                        log_rms=log_rms.astype(np.float16),
                    )
                )
            if len(records) % 1000 == 0 and len(records) > 0:
                print(f"  [{split}] processed {len(records)} utts ({time.time()-t0:.1f}s)", flush=True)

    mel_mean = (mel_sum / max(mel_cnt, 1)).astype(np.float32)
    mel_std = np.sqrt(np.maximum(mel_sq / max(mel_cnt, 1) - mel_mean.astype(np.float64) ** 2, 1e-4)).astype(np.float32)
    total_hrs = sum(r["frames"] for r in records) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0
    train_n = sum(1 for r in records if r["split"] == "train")
    val_n = sum(1 for r in records if r["split"] != "train")

    cache_path = out_dir / "cache_44k.pt"
    torch.save(dict(speaker=args.speaker, mel_mean=mel_mean, mel_std=mel_std, records=records), cache_path)
    summary = dict(
        speaker=args.speaker,
        kept=len(records),
        train=train_n,
        val=val_n,
        hours=round(total_hrs, 2),
        dropped_dur=dropped_dur,
        dropped_bw=dropped_bw,
        bw_p10=round(float(np.percentile(bws, 10)), 2) if bws else 0.0,
        bw_med=round(float(np.median(bws)), 2) if bws else 0.0,
        bw_p90=round(float(np.percentile(bws, 90)), 2) if bws else 0.0,
        elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PREP_DONE:", json.dumps(summary))


if __name__ == "__main__":
    main()
