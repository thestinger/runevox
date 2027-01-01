"""Unified native 44.1 kHz multi-speaker corpus builder for RuneVox v8 (`base.runevox` + `.rvvoice`).

Stages (all idempotent/cached under `--out-dir`, default `/scratch/runevox/datasets/multispeaker_44k`):
  1. Stage WAVs & metadata:
     - All 10 core HiFi-TTS speakers (reusing `6097` already extracted; single streaming pass over
       the 93 parquet shards for the remaining 9 speakers, capped at `--hifi-max-hours` per speaker
       while preserving all official dev/test splits).
     - All 56 curated HiFiTTS-2 donors (`48` train donors + `8` strictly held-out unseen eval speakers)
       already sliced and bandwidth-verified in `/scratch/runevox/datasets/hifitts2/staged_56/metadata.jsonl`.
  2. Exact production Rust batch phonemization (`runevox-phonemize-batch`).
  3. Batched GPU 0-8 kHz Viterbi forced alignment (`RuneVoxAligner` Stage 1 -> 1-round multi-speaker EM
     refinement -> final Viterbi pass with automatic `align_ll` transcript-drift filtering).
  4. Parallel CPU-decimate + GPU `ComplementaryViterbiTracker` clean F0/voicing/log-RMS + exact `A=S*L`
     shared-knot targets + per-speaker physical F0/RMS calibration stats -> compact flat `corpus_v8.pt`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import io
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch import nn
import torch.nn.functional as F

from research.runevox_v7.features import (
    build_acoustic_knot_spans,
    fit_shared_knots_ls_np,
    make_continuous_f0_target_np,
)
from research.runevox_v7.track_f0 import ComplementaryViterbiTracker
from research.stage2_v3.features import STRESS_IDS, is_stress_phone
from research.vocos_v4.features import periodic_hann

from .aligner import (
    ALIGN_NUM_CLASSES,
    CTC_BLANK_ID,
    N_MELS_ALIGN,
    RuneVoxAligner,
    VOCAB_SIZE,
    augment_mel_vtlp,
    collapse_stress_for_alignment,
    detect_leading_silence_frames,
    slaney_mel_basis_align,
    viterbi_align_batch,
    wav_to_align_mel,
)
from .prep_hifi_speaker import measure_bw_khz
from .source44k import HOP_LENGTH_44K, SAMPLE_RATE_44K

ROOT = Path(__file__).resolve().parents[2]
PHONEMIZE_BIN = ROOT / "target/release/runevox-phonemize-batch"
MODELS_DIR = Path(os.environ.get("RUNEVOX_MODELS_DIR") or ROOT.parent / "runevox-models")
LEXICON_BIN = MODELS_DIR / "lexicon.bin"
G2P_TENSORS = MODELS_DIR / "g2p.tensors"


def stage1_collect_utterances(
    out_dir: Path,
    hifi_parquet_dir: Path,
    hifi_6097_cache: Path,
    hifitts2_meta: Path,
    hifi_max_hours: float,
    hifi_min_bw_khz: float,
) -> Path:
    manifest_path = out_dir / "stage1_utterances.jsonl"
    if manifest_path.exists() and manifest_path.stat().st_size > 1_000_000:
        print(f"[stage1] reusing existing {manifest_path}", flush=True)
        return manifest_path

    t0 = time.time()
    records = []

    # 1a. Reuse speaker 6097 from existing cache_44k.pt (capped at hifi_max_hours for train, keep all dev/test!)
    print(f"[stage1] loading existing 6097 metadata from {hifi_6097_cache}...", flush=True)
    b6097 = torch.load(hifi_6097_cache, map_location="cpu", weights_only=False)
    sec_6097 = 0.0
    for r in b6097["records"]:
        dur = r["frames"] * HOP_LENGTH_44K / float(SAMPLE_RATE_44K)
        is_tr = (r["split"] == "train")
        if is_tr and sec_6097 >= hifi_max_hours * 3600.0:
            continue
        if is_tr:
            sec_6097 += dur
        records.append({
            "id": f"hifi_{r['id']}",
            "source": "hifi_tts",
            "speaker": "hifi_6097",
            "role": "core_train",
            "split": "train" if is_tr else "val",
            "book": "6097",
            "wav_path": r["wav_path"],
            "frames": int(r["frames"]),
            "bw_khz": float(r["bw_khz"]),
            "text": r["text"],
            "cached_6097_id": r["id"],
        })
    del b6097
    print(f"[stage1] reused hifi_6097: {sec_6097/3600:.2f}h train + val", flush=True)

    # 1b. Single streaming pass over all 93 HiFi-TTS parquet shards for the other 9 speakers
    wav_root = out_dir / "hifi_wavs"
    wav_root.mkdir(parents=True, exist_ok=True)
    spk_train_sec = collections.defaultdict(float)
    spk_cnt = collections.defaultdict(int)
    shards = sorted(hifi_parquet_dir.glob("*.parquet"))
    # Process dev/test first so every speaker's official val split is guaranteed
    shards = sorted(shards, key=lambda p: (0 if p.name.startswith(("dev.", "test.")) else 1, p.name))

    max_sec = hifi_max_hours * 3600.0
    for si, shard in enumerate(shards, 1):
        split_raw = shard.name.split(".")[0]  # train / dev / test
        is_tr = (split_raw == "train")
        # If all 9 non-6097 speakers hit max_sec on train, we can stop scanning train shards early!
        if is_tr and len(spk_train_sec) >= 9 and all(v >= max_sec for v in spk_train_sec.values()):
            print(f"[stage1] all 9 remaining HiFi-TTS speakers hit {hifi_max_hours}h cap at shard {si}/{len(shards)}", flush=True)
            break

        tbl = pq.read_table(str(shard))
        spks = tbl["speaker"].to_pylist()
        durs = tbl["duration"].to_pylist()
        for i, (s_raw, dur) in enumerate(zip(spks, durs, strict=True)):
            s = str(s_raw)
            if s == "6097":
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
            wav_trim = np.ascontiguousarray(wav[: n_frames * HOP_LENGTH_44K], dtype=np.float32)
            spk_cnt[s] += 1
            uid = f"hifi_{s}_{split_raw}_{spk_cnt[s]:05d}"
            sdir = wav_root / s
            sdir.mkdir(exist_ok=True)
            wp = sdir / f"{uid}.wav"
            if not wp.exists():
                sf.write(str(wp), wav_trim, SAMPLE_RATE_44K, subtype="PCM_16")
            if is_tr:
                spk_train_sec[s] += n_frames * HOP_LENGTH_44K / float(SAMPLE_RATE_44K)
            text = str(tbl["text_no_preprocessing"][i].as_py() or tbl["text"][i].as_py() or "").strip()
            if len(text) < 4:
                continue
            records.append({
                "id": uid,
                "source": "hifi_tts",
                "speaker": f"hifi_{s}",
                "role": "core_train",
                "split": "train" if is_tr else "val",
                "book": s,
                "wav_path": str(wp),
                "frames": int(n_frames),
                "bw_khz": round(bw, 2),
                "text": text,
            })
        if si % 10 == 0 or si == len(shards):
            hrs_s = {k: round(v / 3600, 1) for k, v in sorted(spk_train_sec.items())}
            print(f"[stage1] shard {si:2d}/{len(shards)} ({time.time()-t0:.0f}s) | hrs={hrs_s}", flush=True)

    # 1c. Merge curated 56 HiFiTTS-2 donors (split each speaker by book: hold out smallest book >= 40 utts for cross-book val!)
    h2_by_spk = collections.defaultdict(list)
    with open(hifitts2_meta) as f:
        for line in f:
            d = json.loads(line)
            if not Path(d["wav_path"]).exists():
                continue
            info = sf.info(d["wav_path"])
            if info.samplerate != SAMPLE_RATE_44K:
                continue
            n_frames = info.frames // HOP_LENGTH_44K
            if n_frames < 24 or n_frames > 1250:
                continue
            d["frames"] = int(n_frames)
            h2_by_spk[str(d["speaker"])].append(d)

    h2_added = 0
    for spk, utts in sorted(h2_by_spk.items()):
        by_book = collections.defaultdict(list)
        for u in utts:
            by_book[str(u["book"])].append(u)
        # Pick 1 held-out val book (smallest book with >= 30 utts, else last 40 utts)
        val_book = None
        cands = sorted([(len(v), b) for b, v in by_book.items() if len(v) >= 30])
        if len(by_book) >= 2 and cands:
            val_book = cands[0][1]
        for idx_u, u in enumerate(utts):
            if val_book is not None:
                sp = "val" if str(u["book"]) == val_book and idx_u % 3 == 0 else ("val_book" if str(u["book"]) == val_book else "train")
                # Keep up to ~80 val utts per donor from the held-out book, rest of held-out book stays out of train!
                if str(u["book"]) == val_book:
                    sp = "val"
            else:
                sp = "val" if idx_u >= len(utts) - 40 else "train"
            role = "unseen_eval" if u["role"] == "unseen_eval" else "donor_train"
            records.append({
                "id": f"h2_{u['id']}",
                "source": "hifitts2",
                "speaker": f"h2_{spk}",
                "role": role,
                "split": sp,
                "book": str(u["book"]),
                "wav_path": u["wav_path"],
                "frames": int(u["frames"]),
                "bw_khz": float(u["bw_khz"]),
                "text": u["text"],
            })
            h2_added += 1

    with open(manifest_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    tot_h = sum(r["frames"] for r in records) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0
    print(f"[stage1] DONE: {len(records):,} utterances ({tot_h:.1f}h, hifitts2={h2_added:,}) in {time.time()-t0:.1f}s -> {manifest_path}", flush=True)
    return manifest_path


def _file_sig(path: Path) -> dict | None:
    if not path.exists():
        return None
    st = path.stat()
    return {"path": str(path.resolve()), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _snapshot_sigs(inputs: dict[str, Path]) -> dict[str, dict | None]:
    return {k: _file_sig(p) for k, p in inputs.items()}


def _cache_meta_matches(artifact_path: Path, meta_path: Path, source: str, expected: dict[str, dict | None]) -> bool:
    if not (artifact_path.exists() and artifact_path.stat().st_size > 0 and meta_path.exists()):
        return False
    if any(v is None for v in expected.values()):
        return False
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return False
    return meta.get("source") == source and meta.get("inputs") == expected


def _write_cache_meta_atomic(meta_path: Path, source: str, sigs: dict[str, dict | None]) -> None:
    payload = {"source": source, "inputs": sigs}
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(meta_path)


def stage2_phonemize(out_dir: Path, manifest_path: Path) -> Path:
    ph_path = out_dir / "stage2_phones.jsonl"
    ph_meta = ph_path.with_suffix(".meta.json")
    stage2_inputs = {
        "manifest": manifest_path,
        "phonemize_bin": PHONEMIZE_BIN,
        "lexicon_bin": LEXICON_BIN,
        "g2p_tensors": G2P_TENSORS,
    }
    input_sigs = _snapshot_sigs(stage2_inputs)
    if _cache_meta_matches(ph_path, ph_meta, "stage2", input_sigs):
        print(f"[stage2] reusing existing {ph_path}", flush=True)
        return ph_path

    t0 = time.time()
    if ph_meta.exists():
        ph_meta.unlink()
    records = [json.loads(line) for line in open(manifest_path)]
    inp_lines = [f"{r['id']}\t{r['text'].replace(chr(9), ' ').replace(chr(10), ' ')}\n" for r in records]
    proc = subprocess.run(
        [str(PHONEMIZE_BIN), str(LEXICON_BIN), str(G2P_TENSORS)],
        input="".join(inp_lines).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    id_to_ph = {}
    for line in proc.stdout.decode("utf-8").splitlines():
        uid, ph_str = line.split("\t", 1)
        if ph_str.strip():
            id_to_ph[uid] = [int(x) for x in ph_str.strip().split()]

    kept = 0
    tmp_ph = ph_path.with_name(f"{ph_path.name}.{os.getpid()}.tmp")
    with open(tmp_ph, "w") as f:
        for r in records:
            pids = id_to_ph.get(r["id"])
            if not pids or len(pids) < 3 or len(pids) >= r["frames"]:
                continue
            r["phones"] = pids
            f.write(json.dumps(r) + "\n")
            kept += 1
    if _snapshot_sigs(stage2_inputs) != input_sigs:
        tmp_ph.unlink(missing_ok=True)
        raise RuntimeError(f"Stage 2 upstream input changed during phonemization: {manifest_path}")
    tmp_ph.replace(ph_path)
    _write_cache_meta_atomic(ph_meta, "stage2", input_sigs)
    print(f"[stage2] phonemized {kept:,}/{len(records):,} utterances in {time.time()-t0:.1f}s -> {ph_path}", flush=True)
    return ph_path


def _load_wav_trim_44k(item: tuple[str, int] | tuple[str, int, int]) -> np.ndarray:
    if len(item) == 3:
        path, n_frames, start_frame = item
    else:
        path, n_frames = item
        start_frame = 0
    wav, _ = sf.read(
        path,
        start=int(start_frame) * HOP_LENGTH_44K,
        frames=int(n_frames) * HOP_LENGTH_44K,
        dtype="float32",
    )
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    need = int(n_frames) * HOP_LENGTH_44K
    if len(wav) < need:
        wav = np.pad(wav, (0, need - len(wav)))
    return wav


@torch.inference_mode()
def align_records_batched(
    model: RuneVoxAligner,
    records: list[dict],
    device: torch.device,
    batch_size: int = 64,
    io_workers: int = 8,
    trim_leading_silence: bool = True,
) -> tuple[list[np.ndarray], list[float], list[int]]:
    model.eval()
    win44 = periodic_hann(2048, dtype=torch.float32).to(device)
    basis44 = slaney_mel_basis_align(SAMPLE_RATE_44K, 2048, N_MELS_ALIGN).to(device)
    all_durs: list[np.ndarray] = []
    all_lls: list[float] = []
    all_starts: list[int] = []
    t0 = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) as ex:
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            wavs_raw = list(
                ex.map(_load_wav_trim_44k, [(r["wav_path"], r["frames"], int(r.get("orig_start", 0))) for r in batch])
            )
            B = len(batch)
            trimmed_wavs = []
            trimmed_lens = []
            starts = []
            act_masks = []
            for w, r in zip(wavs_raw, batch, strict=True):
                T_orig = int(r["frames"])
                ph_len = len(r["phones"])
                # Compute RMS reference & onset protection mask BEFORE trimming so removing leading silence
                # cannot shift p90 upward and cause SIL_PRE to trim past an onset Pass 1 preserved!
                w_orig = w[: T_orig * HOP_LENGTH_44K]
                if len(w_orig) < T_orig * HOP_LENGTH_44K:
                    w_orig = np.pad(w_orig, (0, T_orig * HOP_LENGTH_44K - len(w_orig)))
                fr_orig = w_orig.reshape(T_orig, HOP_LENGTH_44K)
                rms_db_orig = 10.0 * np.log10(np.mean(fr_orig.astype(np.float64) ** 2, axis=-1) + 1e-12)
                ref_db_orig = float(np.percentile(rms_db_orig, 90))
                floor_db_orig = float(np.percentile(rms_db_orig, 10))
                thresh_orig = min(ref_db_orig - 18.0, max(ref_db_orig - 24.0, floor_db_orig + 8.0, -55.0))
                act_orig = rms_db_orig >= (ref_db_orig - 18.0)
                vo_arr = r.get("_voiced")
                if vo_arr is not None:
                    act_orig = act_orig | ((rms_db_orig > (ref_db_orig - 24.0)) & (vo_arr[:T_orig] > 0.5))
                onset_hits = np.flatnonzero(rms_db_orig >= thresh_orig)
                if len(onset_hits) > 0:
                    act_orig[int(onset_hits[0])] = True

                if trim_leading_silence:
                    sf_trim = detect_leading_silence_frames(w, HOP_LENGTH_44K, T_orig, min_remaining=ph_len + 4)
                else:
                    sf_trim = int(r.get("start_frame", 0))
                T = T_orig - sf_trim
                wt_np = w_orig[sf_trim * HOP_LENGTH_44K : (sf_trim + T) * HOP_LENGTH_44K]
                trimmed_wavs.append(wt_np)
                trimmed_lens.append(T)
                starts.append(sf_trim)
                act_masks.append(act_orig[sf_trim : sf_trim + T])

            T_max = max(trimmed_lens)
            mel_b = torch.zeros((B, N_MELS_ALIGN, T_max), dtype=torch.float32, device=device)
            mask_b = torch.zeros((B, T_max), dtype=torch.bool, device=device)
            act_b = torch.zeros((B, T_max), dtype=torch.bool, device=device)
            for b, (wt_np, T, act) in enumerate(zip(trimmed_wavs, trimmed_lens, act_masks, strict=True)):
                wt = torch.from_numpy(wt_np)[None].to(device)
                mel_b[b, :, :T] = wav_to_align_mel(wt, SAMPLE_RATE_44K, win44, basis44, T)[0]
                mask_b[b, :T] = True
                act_b[b, :T] = torch.from_numpy(act).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lp = model(mel_b, mask_b)
            if trim_leading_silence:
                durs, lls, lead_sils = viterbi_align_batch(
                    lp,
                    trimmed_lens,
                    [np.asarray(r["phones"], dtype=np.int64) for r in batch],
                    active_speech_mask=act_b,
                    allow_leading_sil=True,
                )
            else:
                durs, lls = viterbi_align_batch(
                    lp,
                    trimmed_lens,
                    [np.asarray(r["phones"], dtype=np.int64) for r in batch],
                    active_speech_mask=act_b,
                    allow_leading_sil=False,
                )
                lead_sils = [0] * B
            all_durs.extend(durs)
            all_lls.extend(lls)
            all_starts.extend([sf + ls for sf, ls in zip(starts, lead_sils, strict=True)])
            if (i // batch_size + 1) % 250 == 0 or i + batch_size >= len(records):
                done = min(i + batch_size, len(records))
                print(f"  [align] {done:,}/{len(records):,} ({done/max(time.time()-t0,1e-3):.0f} utt/s) | mean_ll={np.mean(all_lls[-500:]):.3f}", flush=True)
    return all_durs, all_lls, all_starts


def _run_em_round(
    model: RuneVoxAligner,
    em_pool: list[tuple[dict, np.ndarray, int]],
    device: torch.device,
    steps: int = 1500,
    lr: float = 3e-4,
    tag: str = "EM",
) -> None:
    win44 = periodic_hann(2048, dtype=torch.float32).to(device)
    basis44 = slaney_mel_basis_align(SAMPLE_RATE_44K, 2048, N_MELS_ALIGN).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_ID, reduction="mean", zero_infinity=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for step in range(1, steps + 1):
            model.train()
            batch = random.choices(em_pool, k=32)
            wavs = list(
                ex.map(_load_wav_trim_44k, [(r["wav_path"], r["frames"], int(r.get("orig_start", 0))) for r, _, _ in batch])
            )
            T_lens = [int(r["frames"]) - sf for r, _, sf in batch]
            T_max = max(T_lens)
            B = len(batch)
            mel_b = torch.zeros((B, N_MELS_ALIGN, T_max), dtype=torch.float32, device=device)
            mask_b = torch.zeros((B, T_max), dtype=torch.bool, device=device)
            ftgt_b = np.full((B, T_max), -100, dtype=np.int64)
            in_lens, tgt_cat, tgt_lens = [], [], []
            for b, ((r, d, sf_trim), w, T) in enumerate(zip(batch, wavs, T_lens, strict=True)):
                wt = torch.from_numpy(w[sf_trim * HOP_LENGTH_44K : (sf_trim + T) * HOP_LENGTH_44K])[None].to(device)
                mel_b[b, :, :T] = wav_to_align_mel(wt, SAMPLE_RATE_44K, win44, basis44, T)[0]
                mask_b[b, :T] = True
                ph = np.asarray(r["phones"], dtype=np.int64)
                ac, _ = collapse_stress_for_alignment(ph)
                pos, ac_k = 0, 0
                for p_id, dur in zip(ph, d, strict=True):
                    dur = int(dur)
                    if int(p_id) in STRESS_IDS:
                        lbl = int(ac[min(ac_k, len(ac) - 1)])
                    else:
                        lbl = int(p_id)
                        ac_k += 1
                    end = min(T, pos + dur)
                    ftgt_b[b, pos:end] = lbl
                    pos = end
                in_lens.append(T)
                tgt_cat.append(ac)
                tgt_lens.append(len(ac))
            if random.random() < 0.5:
                mel_b = augment_mel_vtlp(mel_b, mask_b)
            ftgt_t = torch.from_numpy(ftgt_b).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lp_frame, lp_ctc = model(mel_b, mask_b, return_ctc=True)
            # Decoupled framewise CE (no blank!) + separate auxiliary CTC head
            l_ce = F.nll_loss(lp_frame.reshape(-1, VOCAB_SIZE), ftgt_t.reshape(-1), ignore_index=-100)
            l_ctc = ctc_loss_fn(
                lp_ctc.transpose(0, 1),
                torch.from_numpy(np.concatenate(tgt_cat)).to(device, dtype=torch.long),
                torch.tensor(in_lens, device=device, dtype=torch.long),
                torch.tensor(tgt_lens, device=device, dtype=torch.long),
            )
            loss = l_ce + 0.25 * l_ctc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            if step % 500 == 0:
                print(f"  [{tag}] step={step:4d}/{steps} | ce={l_ce.item():.3f} ctc={l_ctc.item():.3f}", flush=True)


def realign_existing_corpus_fast(
    old_corpus_path: Path,
    out_corpus_path: Path,
    aligner_stage1_ckpt: Path,
    device: torch.device,
) -> Path:
    """Fast re-alignment of an existing `corpus_v8.pt`, reusing already-extracted F0/voicing/log-RMS!"""
    t0 = time.time()
    print(f"[realign] loading existing corpus {old_corpus_path}...", flush=True)
    old = torch.load(old_corpus_path, map_location="cpu", weights_only=False)
    U = len(old["ids"])
    p_off, f_off = old["phone_offsets"], old["frame_offsets"]
    old_starts = old["start_frames"] if "start_frames" in old else np.zeros((U,), dtype=np.int32)

    records = []
    for idx in range(U):
        p0, p1 = int(p_off[idx]), int(p_off[idx + 1])
        f0, f1 = int(f_off[idx]), int(f_off[idx + 1])
        records.append(dict(
            old_idx=idx,
            id=old["ids"][idx],
            speaker=old["speakers"][idx],
            role=old["roles"][idx],
            split=old["splits"][idx],
            book=old["books"][idx],
            wav_path=old["wav_paths"][idx],
            frames=int(old["frames"][idx]),
            orig_start=int(old_starts[idx]),
            bw_khz=float(old["bw_khz"][idx]),
            phones=old["phones_flat"][p0:p1].astype(np.int64).tolist(),
            _voiced=old["voiced_flat"][f0:f1].astype(np.float32),
        ))

    order = sorted(range(U), key=lambda i: records[i]["frames"])
    recs_sorted = [records[i] for i in order]

    ckpt = torch.load(aligner_stage1_ckpt, map_location="cpu", weights_only=False)
    model = RuneVoxAligner().to(device)
    model.load_state_dict(ckpt["model"])

    print(f"[realign] Pass 1 blank-free HMM alignment on {U:,} utterances...", flush=True)
    durs1, lls1, starts1 = align_records_batched(model, recs_sorted, device, batch_size=64, trim_leading_silence=True)

    # Round 1 EM across all training speakers (top 75% by align_ll)
    by_spk = collections.defaultdict(list)
    for idx, (r, d, ll, sf_t) in enumerate(zip(recs_sorted, durs1, lls1, starts1, strict=True)):
        if r["role"] != "unseen_eval" and r["split"] == "train" and ll > -2.0 and int(d.max()) <= 63:
            by_spk[r["speaker"]].append((ll, idx))
    em_pool1 = []
    for spk, lst in by_spk.items():
        lst.sort(key=lambda x: -x[0])
        for _, idx in lst[: max(1, min(400, int(len(lst) * 0.75)))]:
            em_pool1.append((recs_sorted[idx], durs1[idx], starts1[idx]))
    print(f"[realign] EM Round 1 on {len(em_pool1):,} utts ({len(by_spk)} speakers)...", flush=True)
    _run_em_round(model, em_pool1, device, steps=1800, lr=3e-4, tag="align-EM1")

    print(f"[realign] Pass 2 alignment on {U:,} utterances...", flush=True)
    durs2, lls2, starts2 = align_records_batched(model, recs_sorted, device, batch_size=64, trim_leading_silence=True)

    # Round 2 EM refinement (sharper boundaries!)
    by_spk2 = collections.defaultdict(list)
    for idx, (r, d, ll, sf_t) in enumerate(zip(recs_sorted, durs2, lls2, starts2, strict=True)):
        if r["role"] != "unseen_eval" and r["split"] == "train" and ll > -1.8 and int(d.max()) <= 63:
            by_spk2[r["speaker"]].append((ll, idx))
    em_pool2 = []
    for spk, lst in by_spk2.items():
        lst.sort(key=lambda x: -x[0])
        for _, idx in lst[: max(1, min(500, int(len(lst) * 0.80)))]:
            em_pool2.append((recs_sorted[idx], durs2[idx], starts2[idx]))
    print(f"[realign] EM Round 2 on {len(em_pool2):,} utts ({len(by_spk2)} speakers)...", flush=True)
    _run_em_round(model, em_pool2, device, steps=1500, lr=1.5e-4, tag="align-EM2")

    torch.save(dict(model=model.state_dict()), out_corpus_path.parent / "aligner_stage2_multispeaker_v2.pt")
    print(f"[realign] Pass 3 final alignment on {U:,} utterances...", flush=True)
    durs_f, lls_f, starts_f = align_records_batched(model, recs_sorted, device, batch_size=64, trim_leading_silence=True)

    # Re-pack corpus reusing existing F0/voiced/conf/log_rms sliced from [sf_trim:] + fresh A=S*L knots!
    ids, speakers, roles, splits, books, wav_paths = [], [], [], [], [], []
    frames_arr, starts_arr, bw_arr, ll_arr = [], [], [], []
    mu_arr, span_arr, rmed_arr, has_pitch_arr = [], [], [], []
    phone_offsets = [0]
    phones_chunks, dur_chunks = [], []
    frame_offsets = [0]
    f0_chunks, v_chunks, conf_chunks, rms_chunks = [], [], [], []
    knot_offsets = [0]
    kf0_chunks, krms_chunks, kw_chunks = [], [], []

    kept, dropped = 0, 0
    for r, du, ll, sf_trim in zip(recs_sorted, durs_f, lls_f, starts_f, strict=True):
        T_new = int(r["frames"]) - int(sf_trim)
        if ll < -2.2 or int(du.max()) > 63 or int(du.sum()) != T_new or T_new < 20:
            dropped += 1
            continue
        oi = r["old_idx"]
        f0_o, f1_o = int(f_off[oi]), int(f_off[oi + 1])
        f0_st = old["f0_st_flat"][f0_o + sf_trim : f1_o].astype(np.float32)
        v_mask = old["voiced_flat"][f0_o + sf_trim : f1_o].astype(np.bool_)
        conf = old["conf_flat"][f0_o + sf_trim : f1_o].astype(np.float32)
        log_rms = old["log_rms_flat"][f0_o + sf_trim : f1_o].astype(np.float32)
        if len(f0_st) != T_new:
            dropped += 1
            continue
        ph = np.asarray(r["phones"], dtype=np.int64)
        f0_cont, w_f0, mu_u = make_continuous_f0_target_np(f0_st, v_mask, conf)
        has_p = int(v_mask.sum()) >= 4
        span_u = float(np.percentile(f0_st[v_mask], 90) - np.percentile(f0_st[v_mask], 10)) if has_p else 2.0
        rmed_u = float(np.median(log_rms))
        k_f0, k_w, _ = fit_shared_knots_ls_np(f0_cont, w_f0, ph, du, prior_val=mu_u)
        k_rms, _, _ = fit_shared_knots_ls_np(log_rms, np.ones(T_new, dtype=np.float64), ph, du, prior_val=rmed_u)

        ids.append(r["id"])
        speakers.append(r["speaker"])
        roles.append(r["role"])
        splits.append(r["split"])
        books.append(r["book"])
        wav_paths.append(r["wav_path"])
        frames_arr.append(T_new)
        starts_arr.append(int(r["orig_start"]) + int(sf_trim))
        bw_arr.append(float(r["bw_khz"]))
        ll_arr.append(float(ll))
        mu_arr.append(mu_u)
        span_arr.append(span_u)
        rmed_arr.append(rmed_u)
        has_pitch_arr.append(has_p)

        phones_chunks.append(ph.astype(np.uint8))
        dur_chunks.append(np.clip(du, 1, 255).astype(np.uint8))
        phone_offsets.append(phone_offsets[-1] + len(ph))

        f0_chunks.append(f0_st.astype(np.float16))
        v_chunks.append(v_mask.astype(np.bool_))
        conf_chunks.append(conf.astype(np.float16))
        rms_chunks.append(log_rms.astype(np.float16))
        frame_offsets.append(frame_offsets[-1] + T_new)

        kf0_chunks.append(k_f0.astype(np.float16))
        krms_chunks.append(k_rms.astype(np.float16))
        kw_chunks.append(k_w.astype(np.float16))
        knot_offsets.append(knot_offsets[-1] + len(k_f0))
        kept += 1

    # Recompute speaker_stats on trimmed train split
    spk_stats = {}
    spk_indices = collections.defaultdict(list)
    for idx, (s, sp) in enumerate(zip(speakers, splits, strict=True)):
        if sp == "train":
            spk_indices[s].append(idx)
    for s, idxs in sorted(spk_indices.items()):
        mus = np.array([mu_arr[k] for k in idxs if has_pitch_arr[k]], dtype=np.float32)
        rmeds = np.array([rmed_arr[k] for k in idxs], dtype=np.float32)
        vf0 = np.concatenate([f0_chunks[k].astype(np.float32)[v_chunks[k]] for k in idxs if v_chunks[k].any()])
        spk_stats[s] = dict(
            n_train=len(idxs),
            hours=round(sum(frames_arr[k] for k in idxs) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0, 2),
            mu_mean=float(np.mean(mus)) if len(mus) else 18.0,
            mu_std=float(max(np.std(mus), 0.5)) if len(mus) else 2.0,
            rmed_mean=float(np.mean(rmeds)),
            rmed_std=float(max(np.std(rmeds), 0.1)),
            f0_p005_st=float(np.percentile(vf0, 0.5)) if len(vf0) else 6.0,
            f0_p995_st=float(np.percentile(vf0, 99.5)) if len(vf0) else 36.0,
            f0_med_hz=round(float(55.0 * (2.0 ** (np.median(vf0) / 12.0))), 1) if len(vf0) else 150.0,
        )

    blob = dict(
        ids=ids,
        speakers=speakers,
        roles=roles,
        splits=splits,
        books=books,
        wav_paths=wav_paths,
        frames=np.asarray(frames_arr, dtype=np.int32),
        start_frames=np.asarray(starts_arr, dtype=np.int32),
        bw_khz=np.asarray(bw_arr, dtype=np.float32),
        align_ll=np.asarray(ll_arr, dtype=np.float32),
        mu_u=np.asarray(mu_arr, dtype=np.float32),
        span_u=np.asarray(span_arr, dtype=np.float32),
        rmed_u=np.asarray(rmed_arr, dtype=np.float32),
        has_pitch=np.asarray(has_pitch_arr, dtype=np.bool_),
        phone_offsets=np.asarray(phone_offsets, dtype=np.int64),
        phones_flat=np.concatenate(phones_chunks),
        durations_flat=np.concatenate(dur_chunks),
        frame_offsets=np.asarray(frame_offsets, dtype=np.int64),
        f0_st_flat=np.concatenate(f0_chunks),
        voiced_flat=np.concatenate(v_chunks),
        conf_flat=np.concatenate(conf_chunks),
        log_rms_flat=np.concatenate(rms_chunks),
        knot_offsets=np.asarray(knot_offsets, dtype=np.int64),
        f0_knots_flat=np.concatenate(kf0_chunks),
        rms_knots_flat=np.concatenate(krms_chunks),
        knot_w_flat=np.concatenate(kw_chunks),
        speaker_stats=spk_stats,
    )
    meta_p = out_corpus_path.with_suffix(".meta.json")
    if meta_p.exists():
        meta_p.unlink()
    tmp_p = out_corpus_path.with_suffix(".pt.tmp")
    torch.save(blob, tmp_p)
    tmp_p.replace(out_corpus_path)
    tot_h = sum(frames_arr) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0
    print(f"[realign] DONE: kept={kept:,} dropped={dropped:,} ({tot_h:.1f}h) in {(time.time()-t0)/60:.1f}m -> {out_corpus_path}", flush=True)
    return out_corpus_path


def stage3_align_and_refine(out_dir: Path, ph_path: Path, aligner_stage1_ckpt: Path, device: torch.device) -> Path:
    aligned_path = out_dir / "stage3_aligned_v3.jsonl"
    aligned_meta = aligned_path.with_suffix(".meta.json")
    stage3_inputs = {"phones": ph_path, "aligner_ckpt": aligner_stage1_ckpt}
    input_sigs = _snapshot_sigs(stage3_inputs)
    if _cache_meta_matches(aligned_path, aligned_meta, "stage3", input_sigs):
        print(f"[stage3] reusing existing {aligned_path}", flush=True)
        return aligned_path

    t0 = time.time()
    if aligned_meta.exists():
        aligned_meta.unlink()
    records = [json.loads(line) for line in open(ph_path)]
    order = sorted(range(len(records)), key=lambda i: records[i]["frames"])
    records_sorted = [records[i] for i in order]

    ckpt = torch.load(aligner_stage1_ckpt, map_location="cpu", weights_only=False)
    model = RuneVoxAligner().to(device)
    model.load_state_dict(ckpt["model"])

    print(f"[stage3] Pass 1 Viterbi alignment on {len(records_sorted):,} utterances...", flush=True)
    durs1, lls1, starts1 = align_records_batched(model, records_sorted, device, batch_size=64)

    by_spk = collections.defaultdict(list)
    for idx, (r, d, ll) in enumerate(zip(records_sorted, durs1, lls1, strict=True)):
        if r["role"] != "unseen_eval" and r["split"] == "train" and ll > -2.0 and int(d.max()) <= 63:
            by_spk[r["speaker"]].append((ll, idx))

    em_pool = []
    for spk, lst in by_spk.items():
        lst.sort(key=lambda x: -x[0])
        take = lst[: max(1, min(400, int(len(lst) * 0.75)))]
        for _, idx in take:
            em_pool.append((records_sorted[idx], durs1[idx], starts1[idx]))

    print(f"[stage3] Multi-speaker EM refinement on {len(em_pool):,} utterances across {len(by_spk)} speakers...", flush=True)
    _run_em_round(model, em_pool, device, steps=2000, lr=3e-4, tag="align-EM")

    print(f"[stage3] Pass 2 final Viterbi alignment on {len(records_sorted):,} utterances...", flush=True)
    durs2, lls2, starts2 = align_records_batched(model, records_sorted, device, batch_size=64)

    kept = 0
    dropped = 0
    tmp_path = aligned_path.with_name(f"{aligned_path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "w") as f:
        for r, d, ll, sf_trim in zip(records_sorted, durs2, lls2, starts2, strict=True):
            T_new = int(r["frames"]) - int(sf_trim)
            if ll < -2.2 or int(d.max()) > 63 or int(d.sum()) != T_new:
                dropped += 1
                continue
            r["start_frame"] = int(sf_trim)
            r["frames"] = T_new
            r["durations"] = [int(x) for x in d.tolist()]
            r["align_ll"] = round(float(ll), 4)
            f.write(json.dumps(r) + "\n")
            kept += 1
    if _snapshot_sigs(stage3_inputs) != input_sigs:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Stage 3 upstream inputs changed during alignment: {stage3_inputs}")
    tmp_aligner = out_dir / f"aligner_stage2_multispeaker.pt.{os.getpid()}.tmp"
    torch.save(dict(model=model.state_dict()), tmp_aligner)
    tmp_aligner.replace(out_dir / "aligner_stage2_multispeaker.pt")
    tmp_path.replace(aligned_path)
    _write_cache_meta_atomic(aligned_meta, "stage3", input_sigs)
    print(f"[stage3] DONE: kept={kept:,}, dropped_align={dropped:,} in {(time.time()-t0)/60:.1f}m -> {aligned_path}", flush=True)
    return aligned_path


def _load_and_decimate_22k(item: tuple[str, int] | tuple[str, int, int]) -> np.ndarray:
    wav44 = _load_wav_trim_44k(item)
    n_frames = int(item[1])
    return resample_poly(wav44, 1, 2).astype(np.float32)[: n_frames * 256]


def stage4_track_f0_and_pack(
    out_dir: Path,
    aligned_path: Path,
    hifi_6097_cache: Path,
    device: torch.device,
) -> Path:
    cache_path = out_dir / "corpus_v8_v3.pt"
    meta_path = cache_path.with_suffix(".meta.json")
    aligned_stat = aligned_path.stat() if aligned_path.exists() else None
    if cache_path.exists() and cache_path.stat().st_size > 10_000_000 and meta_path.exists() and aligned_stat is not None:
        try:
            meta = json.loads(meta_path.read_text())
            if (
                meta.get("source") == "stage4"
                and meta.get("aligned_path") == str(aligned_path.resolve())
                and meta.get("aligned_size") == aligned_stat.st_size
                and meta.get("aligned_mtime_ns") == aligned_stat.st_mtime_ns
            ):
                print(f"[stage4] reusing existing {cache_path}", flush=True)
                return cache_path
        except Exception:
            pass

    t0 = time.time()
    records = [json.loads(line) for line in open(aligned_path)]
    print(f"[stage4] extracting clean F0/voicing/RMS + A=S*L knots for {len(records):,} utterances...", flush=True)

    # Reuse precomputed F0/voiced/conf/log_rms for 6097!
    cached_6097 = {}
    if hifi_6097_cache.exists():
        b6097 = torch.load(hifi_6097_cache, map_location="cpu", weights_only=False)
        for r in b6097["records"]:
            cached_6097[r["id"]] = (
                r["f0_st"].astype(np.float32),
                r["voiced"].astype(np.bool_),
                r["conf"].astype(np.float32),
                r["log_rms"].astype(np.float32),
            )
        del b6097

    tracker = ComplementaryViterbiTracker(device=device)

    # Flat packed arrays (compact, fast to load into RAM!)
    ids, speakers, roles, splits, books, wav_paths = [], [], [], [], [], []
    frames_arr, starts_arr, bw_arr, ll_arr = [], [], [], []
    mu_arr, span_arr, rmed_arr, has_pitch_arr = [], [], [], []

    phone_offsets = [0]
    phones_chunks, dur_chunks = [], []
    frame_offsets = [0]
    f0_chunks, v_chunks, conf_chunks, rms_chunks = [], [], [], []
    knot_offsets = [0]
    kf0_chunks, krms_chunks, kw_chunks = [], [], []

    def append_record(r, f0_st, voiced, conf, log_rms):
        ph = np.asarray(r["phones"], dtype=np.int64)
        du = np.asarray(r["durations"], dtype=np.int64)
        T = int(r["frames"])
        sf0 = int(r.get("start_frame", 0))
        assert len(f0_st) == T and len(voiced) == T and len(conf) == T and len(log_rms) == T, (
            f"Acoustic track length mismatch for {r['id']}: len={len(f0_st)} != T={T} (start_frame={sf0})"
        )
        v_mask = voiced.astype(np.bool_)
        f0_cont, w_f0, mu_u = make_continuous_f0_target_np(f0_st, v_mask, conf)
        has_p = int(v_mask.sum()) >= 4
        if has_p:
            vf0 = f0_st[v_mask]
            span_u = float(np.percentile(vf0, 90) - np.percentile(vf0, 10))
        else:
            span_u = 2.0
        rmed_u = float(np.median(log_rms))
        # Fit exact A=S*L shared knots (matching v7 parity!)
        k_f0, k_w, _ = fit_shared_knots_ls_np(f0_cont, w_f0, ph, du, prior_val=mu_u)
        k_rms, _, _ = fit_shared_knots_ls_np(log_rms, np.ones(T, dtype=np.float64), ph, du, prior_val=rmed_u)

        ids.append(r["id"])
        speakers.append(r["speaker"])
        roles.append(r["role"])
        splits.append(r["split"])
        books.append(r["book"])
        wav_paths.append(r["wav_path"])
        frames_arr.append(T)
        starts_arr.append(sf0)
        bw_arr.append(float(r["bw_khz"]))
        ll_arr.append(float(r["align_ll"]))
        mu_arr.append(mu_u)
        span_arr.append(span_u)
        rmed_arr.append(rmed_u)
        has_pitch_arr.append(has_p)

        phones_chunks.append(ph.astype(np.uint8))
        dur_chunks.append(np.clip(du, 1, 255).astype(np.uint8))
        phone_offsets.append(phone_offsets[-1] + len(ph))

        f0_chunks.append(f0_st.astype(np.float16))
        v_chunks.append(v_mask.astype(np.bool_))
        conf_chunks.append(conf.astype(np.float16))
        rms_chunks.append(log_rms.astype(np.float16))
        frame_offsets.append(frame_offsets[-1] + T)

        kf0_chunks.append(k_f0.astype(np.float16))
        krms_chunks.append(k_rms.astype(np.float16))
        kw_chunks.append(k_w.astype(np.float16))
        knot_offsets.append(knot_offsets[-1] + len(k_f0))

    # Process in chunks of 128 using 8 parallel CPU workers for resample_poly while GPU runs Viterbi F0!
    chunk_sz = 128
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i in range(0, len(records), chunk_sz):
            batch = records[i : i + chunk_sz]
            need_idx = []
            for j, r in enumerate(batch):
                cid = r.get("cached_6097_id")
                sf0 = int(r.get("start_frame", 0))
                T = int(r["frames"])
                if cid not in cached_6097 or len(cached_6097[cid][0]) < sf0 + T:
                    need_idx.append(j)
            wav22_map = {}
            if need_idx:
                wav22_list = list(
                    ex.map(
                        _load_and_decimate_22k,
                        [(batch[j]["wav_path"], int(batch[j]["frames"]), int(batch[j].get("start_frame", 0))) for j in need_idx],
                    )
                )
                for j, w22 in zip(need_idx, wav22_list, strict=True):
                    wav22_map[j] = w22

            for j, r in enumerate(batch):
                sf0 = int(r.get("start_frame", 0))
                T = int(r["frames"])
                if j not in wav22_map:
                    c_f0, c_v, c_conf, c_rms = cached_6097[r["cached_6097_id"]]
                    f0_st = c_f0[sf0 : sf0 + T]
                    voiced = c_v[sf0 : sf0 + T]
                    conf = c_conf[sf0 : sf0 + T]
                    log_rms = c_rms[sf0 : sf0 + T]
                else:
                    f0_st, voiced, _, conf, log_rms = tracker.track_utterance(wav22_map[j], T)
                append_record(r, f0_st, voiced, conf, log_rms)

            done = min(i + chunk_sz, len(records))
            if done % 5120 < chunk_sz or done == len(records):
                print(f"  [stage4] {done:,}/{len(records):,} ({done/max(time.time()-t0,1e-3):.1f} utt/s, {(time.time()-t0)/60:.1f}m)", flush=True)

    # Compute per-speaker physical F0 & RMS calibration stats on train split
    spk_stats = {}
    spk_indices = collections.defaultdict(list)
    for idx, (s, sp) in enumerate(zip(speakers, splits, strict=True)):
        if sp == "train":
            spk_indices[s].append(idx)
    for s, idxs in sorted(spk_indices.items()):
        mus = np.array([mu_arr[k] for k in idxs if has_pitch_arr[k]], dtype=np.float32)
        rmeds = np.array([rmed_arr[k] for k in idxs], dtype=np.float32)
        vf0 = np.concatenate([f0_chunks[k].astype(np.float32)[v_chunks[k]] for k in idxs if v_chunks[k].any()])
        spk_stats[s] = dict(
            n_train=len(idxs),
            hours=round(sum(frames_arr[k] for k in idxs) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0, 2),
            mu_mean=float(np.mean(mus)) if len(mus) else 18.0,
            mu_std=float(max(np.std(mus), 0.5)) if len(mus) else 2.0,
            rmed_mean=float(np.mean(rmeds)),
            rmed_std=float(max(np.std(rmeds), 0.1)),
            f0_p005_st=float(np.percentile(vf0, 0.5)) if len(vf0) else 6.0,
            f0_p995_st=float(np.percentile(vf0, 99.5)) if len(vf0) else 36.0,
            f0_med_hz=round(float(55.0 * (2.0 ** (np.median(vf0) / 12.0))), 1) if len(vf0) else 150.0,
        )

    blob = dict(
        ids=ids,
        speakers=speakers,
        roles=roles,
        splits=splits,
        books=books,
        wav_paths=wav_paths,
        frames=np.asarray(frames_arr, dtype=np.int32),
        start_frames=np.asarray(starts_arr, dtype=np.int32),
        bw_khz=np.asarray(bw_arr, dtype=np.float32),
        align_ll=np.asarray(ll_arr, dtype=np.float32),
        mu_u=np.asarray(mu_arr, dtype=np.float32),
        span_u=np.asarray(span_arr, dtype=np.float32),
        rmed_u=np.asarray(rmed_arr, dtype=np.float32),
        has_pitch=np.asarray(has_pitch_arr, dtype=np.bool_),
        phone_offsets=np.asarray(phone_offsets, dtype=np.int64),
        phones_flat=np.concatenate(phones_chunks),
        durations_flat=np.concatenate(dur_chunks),
        frame_offsets=np.asarray(frame_offsets, dtype=np.int64),
        f0_st_flat=np.concatenate(f0_chunks),
        voiced_flat=np.concatenate(v_chunks),
        conf_flat=np.concatenate(conf_chunks),
        log_rms_flat=np.concatenate(rms_chunks),
        knot_offsets=np.asarray(knot_offsets, dtype=np.int64),
        f0_knots_flat=np.concatenate(kf0_chunks),
        rms_knots_flat=np.concatenate(krms_chunks),
        knot_w_flat=np.concatenate(kw_chunks),
        speaker_stats=spk_stats,
    )
    if meta_path.exists():
        meta_path.unlink()
    tmp_cache = cache_path.with_suffix(".pt.tmp")
    torch.save(blob, tmp_cache)
    tmp_cache.replace(cache_path)
    if aligned_stat is not None:
        meta_path.write_text(
            json.dumps(
                {
                    "source": "stage4",
                    "aligned_path": str(aligned_path.resolve()),
                    "aligned_size": aligned_stat.st_size,
                    "aligned_mtime_ns": aligned_stat.st_mtime_ns,
                },
                indent=2,
            )
            + "\n"
        )
    (out_dir / "speaker_stats.json").write_text(json.dumps(spk_stats, indent=2) + "\n")
    tot_h = sum(frames_arr) * HOP_LENGTH_44K / float(SAMPLE_RATE_44K) / 3600.0
    print(f"[stage4] CORPUS_V8_DONE: {len(ids):,} utts ({tot_h:.1f}h) across {len(spk_stats)} speakers in {(time.time()-t0)/60:.1f}m -> {cache_path}", flush=True)
    return cache_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/runevox/datasets/multispeaker_44k"))
    ap.add_argument("--hifi-parquet-dir", type=Path, default=Path("/scratch/runevox/datasets/hifi_tts/parquet"))
    ap.add_argument("--hifi-6097-cache", type=Path, default=Path("/scratch/runevox/datasets/hifi_tts/spk_6097/cache_44k.pt"))
    ap.add_argument("--hifitts2-meta", type=Path, default=Path("/scratch/runevox/datasets/hifitts2/staged_56/metadata.jsonl"))
    ap.add_argument("--aligner-ckpt", type=Path, default=Path("/scratch/runevox/runevox_v8/aligner_stage1_v2.pt"))
    ap.add_argument("--hifi-max-hours", type=float, default=12.0)
    ap.add_argument("--hifi-min-bw-khz", type=float, default=14.5)
    ap.add_argument("--realign-from", type=Path, default=None, help="Fast-realign existing corpus_v8.pt reusing F0/RMS.")
    ap.add_argument("--realign-out", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.realign_from is not None:
        out_p = args.realign_out or (args.out_dir / "corpus_v8_v3_realigned.pt")
        realign_existing_corpus_fast(args.realign_from, out_p, args.aligner_ckpt, dev)
        return

    m1 = stage1_collect_utterances(
        args.out_dir, args.hifi_parquet_dir, args.hifi_6097_cache, args.hifitts2_meta,
        args.hifi_max_hours, args.hifi_min_bw_khz,
    )
    m2 = stage2_phonemize(args.out_dir, m1)
    m3 = stage3_align_and_refine(args.out_dir, m2, args.aligner_ckpt, dev)
    stage4_track_f0_and_pack(args.out_dir, m3, args.hifi_6097_cache, dev)


if __name__ == "__main__":
    main()
