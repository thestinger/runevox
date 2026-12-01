"""Stage 2 v3 sealed corpus loader, centered-YIN frame-level prosody cache, and length-bucketed batching."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

from research.vocos_v4.data import ROOT, SEAL, file_hash, load_wav_pcm16, read_json
from . import IMPORT_CODE_HASHES
from .features import (
    HOP_LENGTH,
    MIN_F0_SPAN_ST,
    N_MELS,
    SIDE_FEAT_DIM,
    build_frame_expansion_indices,
    compute_half_phone_targets_from_frames,
    compute_phrase_style_raw,
    extract_phone_side_features,
    extract_word_spans,
    extract_yin_f0_and_rms,
    is_separator_phone,
    is_stress_phone,
    jitter_lexical_durations,
    mel_basis_sha256,
    mel_stats_12483,
    mel_stats_sha256,
    periodic_hann,
    slaney_mel_basis,
    standardize_mel,
    waveform_to_mel,
)

RUNS = Path("/scratch/runevox/stage2_v3")
CACHE_DIR = RUNS / "cache"
CACHE_VERSION = "stage2_v3_centered_yin_cache_v1"


def normalize_transcript(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def build_s2_dev_split(train_rows: list[dict], eval_texts: set[str]) -> tuple[list[str], list[str], list[str]]:
    """Identical deterministic 128-record s2-dev holdout (32 cal + 96 confirm) with zero overlap with 89 eval cases."""
    by_norm: dict[str, list[dict]] = {}
    for r in train_rows:
        norm = normalize_transcript(r["text"])
        if norm in eval_texts:
            continue
        by_norm.setdefault(norm, []).append(r)

    scored = []
    for norm, group in by_norm.items():
        if len(group) != 1:
            continue
        h = hashlib.sha256(f"s2-dev/{norm}".encode("utf-8")).hexdigest()
        scored.append((h, group[0]))
    scored.sort(key=lambda x: x[0])
    dev_rows = [r for _, r in scored[:128]]
    if len(dev_rows) != 128:
        raise RuntimeError(f"Expected 128 s2-dev records, got {len(dev_rows)}")

    by_len = sorted(dev_rows, key=lambda r: (int(r["frames"]), r["id"]))
    cal_ids = [r["id"] for i, r in enumerate(by_len) if i % 4 == 1]
    confirm_ids = [r["id"] for i, r in enumerate(by_len) if i % 4 != 1]
    dev_ids = [r["id"] for r in dev_rows]
    assert len(cal_ids) == 32 and len(confirm_ids) == 96
    return dev_ids, cal_ids, confirm_ids


def _load_all_eval_normalized_texts() -> set[str]:
    cf = read_json(SEAL / "candidate-frontend.json")
    cohorts = read_json(SEAL / "cohorts.json")
    texts = {normalize_transcript(c["text"]) for c in cf["cases"]}
    for key in ("reconstruction", "continuity", "pronunciation", "detail"):
        for r in cohorts[key]:
            texts.add(normalize_transcript(r["text"]))
    return texts


@dataclass
class Stage2V3Utterance:
    id: str
    text: str
    split_tag: str
    phones: np.ndarray            # [P] int64
    durations: np.ndarray         # [P] int64
    side_feats: np.ndarray        # [P, 10] float32
    is_stress: np.ndarray         # [P] bool
    is_sep: np.ndarray            # [P] bool
    word_spans: list[tuple[int, int]]
    frames: int
    mel_std: np.ndarray           # [100, T] float16
    voiced_frame: np.ndarray      # [T] bool
    f0_st_frame: np.ndarray       # [T] float16 (centered, glitch-repaired, 3-tap median smoothed)
    log_rms_frame: np.ndarray     # [T] float16
    phrase_raw: np.ndarray        # [3] float32: [med_f0_st, log_span_st, med_log_rms]
    phrase_has_pitch: bool
    f0_knots_norm: np.ndarray     # [P, 2] float32
    f0_obs_mask: np.ndarray       # [P, 2] bool
    f0_valid_mask: np.ndarray     # [P, 2] bool
    rms_knots_raw: np.ndarray     # [P, 2] float32


def _cache_identity(records_sha: str, cohorts_sha: str) -> str:
    h = hashlib.sha256()
    h.update(CACHE_VERSION.encode())
    h.update(records_sha.encode())
    h.update(cohorts_sha.encode())
    h.update(mel_basis_sha256().encode())
    h.update(mel_stats_sha256().encode())
    h.update(IMPORT_CODE_HASHES["code/features.py"].encode())
    return h.hexdigest()[:16]


def ensure_feature_cache(
    rows: list[dict],
    records_sha: str,
    cohorts_sha: str,
    device: str = "cuda:0",
    verify_wav_hashes: bool = True,
) -> Path:
    """Precompute and atomically cache standardized mels + exact centered YIN voicing/F0/RMS for all 12,499 records."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = _cache_identity(records_sha, cohorts_sha)
    cache_path = CACHE_DIR / f"features_{tag}.pt"
    if cache_path.exists():
        return cache_path

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    mel_basis = slaney_mel_basis(device=dev)
    window = periodic_hann(device=dev)
    m_mean, m_std = mel_stats_12483(device=dev)

    def _read_pcm(row: dict) -> tuple[str, np.ndarray, int]:
        path = ROOT / row["wav"]
        if verify_wav_hashes and file_hash(path) != row["wav_sha256"]:
            raise ValueError(f"WAV hash mismatch for {row['id']}")
        pcm = load_wav_pcm16(path, expected_samples=row["samples"])
        t = len(pcm) // HOP_LENGTH
        if t != row["frames"] or sum(row["durations"]) != t:
            raise ValueError(f"Frame/duration mismatch for {row['id']}")
        return row["id"], pcm, t

    print(f"[stage2_v3] Building centered-YIN feature cache {cache_path.name} for {len(rows)} utterances on {dev}...", flush=True)
    mels_f16: list[np.ndarray] = []
    voiced_list: list[np.ndarray] = []
    f0_list: list[np.ndarray] = []
    rms_list: list[np.ndarray] = []
    phrase_raws = np.zeros((len(rows), 3), dtype=np.float32)
    phrase_has_pitch = np.zeros((len(rows),), dtype=np.bool_)
    ids: list[str] = []

    with ThreadPoolExecutor(max_workers=12) as pool:
        loaded = list(pool.map(_read_pcm, rows))

    with torch.inference_mode():
        for idx, (row, (uid, pcm, t)) in enumerate(zip(rows, loaded, strict=True)):
            wav = torch.from_numpy(pcm.astype(np.float32) / np.float32(32768.0)).to(dev)
            mel_raw = waveform_to_mel(wav, mel_basis=mel_basis, window=window, n_frames=t)
            mel_s = standardize_mel(mel_raw, mean=m_mean, std=m_std).cpu().numpy().astype(np.float16)
            voiced, f0_st, log_rms = extract_yin_f0_and_rms(wav, n_frames=t, device=dev, repair=True)
            p_raw, hp = compute_phrase_style_raw(voiced, f0_st, log_rms)

            ids.append(uid)
            mels_f16.append(mel_s)
            voiced_list.append(voiced.astype(np.bool_))
            f0_list.append(f0_st.astype(np.float16))
            rms_list.append(log_rms.astype(np.float16))
            phrase_raws[idx] = p_raw
            phrase_has_pitch[idx] = hp
            if (idx + 1) % 2500 == 0 or (idx + 1) == len(rows):
                print(f"[stage2_v3] Cached {idx + 1}/{len(rows)} utterances", flush=True)

    mel_offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    for i, m in enumerate(mels_f16):
        mel_offsets[i + 1] = mel_offsets[i] + m.shape[1]
    mel_flat = np.concatenate(mels_f16, axis=1)
    voiced_flat = np.concatenate(voiced_list, axis=0)
    f0_st_flat = np.concatenate(f0_list, axis=0)
    log_rms_flat = np.concatenate(rms_list, axis=0)

    payload = dict(
        version=CACHE_VERSION,
        records_sha256=records_sha,
        cohorts_sha256=cohorts_sha,
        mel_basis_sha256=mel_basis_sha256(),
        mel_stats_sha256=mel_stats_sha256(),
        ids=ids,
        mel_offsets=mel_offsets,
        mel_flat=mel_flat,
        voiced_flat=voiced_flat,
        f0_st_flat=f0_st_flat,
        log_rms_flat=log_rms_flat,
        phrase_raws=phrase_raws,
        phrase_has_pitch=phrase_has_pitch,
    )
    fd, tmp_name = tempfile.mkstemp(dir=CACHE_DIR, prefix="tmp_cache_", suffix=".pt")
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        with open(tmp_name, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_name, cache_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    print(f"[stage2_v3] Saved feature cache: {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return cache_path


class Stage2V3Corpus:
    """In-RAM corpus for Stage 2 v3 pilot (12,355 train / 32 cal / 96 confirm / 16 continuity) or full refit."""

    def __init__(self, full_train: bool = False, device: str = "cuda:0", verify_wav_hashes: bool = True):
        records_bytes = (SEAL / "training-records.jsonl").read_bytes()
        cohorts_bytes = (SEAL / "cohorts.json").read_bytes()
        cf_bytes = (SEAL / "candidate-frontend.json").read_bytes()
        self.records_sha256 = hashlib.sha256(records_bytes).hexdigest()
        self.cohorts_sha256 = hashlib.sha256(cohorts_bytes).hexdigest()
        self.frontend_sha256 = hashlib.sha256(cf_bytes).hexdigest()

        all_rows = [json.loads(line) for line in records_bytes.splitlines()]
        train_all_rows = [r for r in all_rows if r["split"] == "training"]
        val_rows = [r for r in all_rows if r["split"] == "validation"]
        if len(train_all_rows) != 12483 or len(val_rows) != 16:
            raise ValueError(f"Unexpected split sizes: {len(train_all_rows)} train, {len(val_rows)} val")

        eval_texts = _load_all_eval_normalized_texts()
        dev_ids, cal_ids, confirm_ids = build_s2_dev_split(train_all_rows, eval_texts)
        cal_set = set(cal_ids)
        confirm_set = set(confirm_ids)
        self.dev_ids = dev_ids
        self.cal_ids = cal_ids
        self.confirm_ids = confirm_ids
        self.full_train = bool(full_train)

        cache_path = ensure_feature_cache(
            all_rows,
            self.records_sha256,
            self.cohorts_sha256,
            device=device,
            verify_wav_hashes=verify_wav_hashes,
        )
        blob = torch.load(cache_path, weights_only=False, map_location="cpu")
        if blob["records_sha256"] != self.records_sha256 or blob["mel_stats_sha256"] != mel_stats_sha256():
            raise ValueError("Feature cache identity mismatch")

        self.train_items: list[Stage2V3Utterance] = []
        self.cal_items: list[Stage2V3Utterance] = []
        self.confirm_items: list[Stage2V3Utterance] = []
        self.continuity_items: list[Stage2V3Utterance] = []

        mel_offsets = blob["mel_offsets"]
        mel_flat = blob["mel_flat"]
        voiced_flat = blob["voiced_flat"]
        f0_st_flat = blob["f0_st_flat"]
        log_rms_flat = blob["log_rms_flat"]
        phrase_raws = blob["phrase_raws"]
        phrase_hp = blob["phrase_has_pitch"]

        for idx, row in enumerate(all_rows):
            uid = row["id"]
            assert blob["ids"][idx] == uid
            phones = np.asarray(row["phones"], dtype=np.int64)
            durs = np.asarray(row["durations"], dtype=np.int64)
            m0, m1 = int(mel_offsets[idx]), int(mel_offsets[idx + 1])
            v_f = voiced_flat[m0:m1]
            f0_f = f0_st_flat[m0:m1]
            rms_f = log_rms_flat[m0:m1]
            p_raw = phrase_raws[idx]
            hp = bool(phrase_hp[idx])
            med_f0 = float(p_raw[0])
            span_f0 = max(float(np.exp(p_raw[1])), MIN_F0_SPAN_ST)
            f0_kn, f0_obs, f0_val, rms_kn = compute_half_phone_targets_from_frames(
                durs, v_f, f0_f.astype(np.float32), rms_f.astype(np.float32), med_f0, span_f0, hp
            )
            if row["split"] == "validation":
                tag = "continuity"
            elif uid in cal_set:
                tag = "s2_cal"
            elif uid in confirm_set:
                tag = "s2_confirm"
            else:
                tag = "train"
            utt = Stage2V3Utterance(
                id=uid,
                text=row["text"],
                split_tag=tag,
                phones=phones,
                durations=durs,
                side_feats=extract_phone_side_features(phones),
                is_stress=is_stress_phone(phones),
                is_sep=is_separator_phone(phones),
                word_spans=extract_word_spans(phones),
                frames=int(row["frames"]),
                mel_std=mel_flat[:, m0:m1],
                voiced_frame=v_f,
                f0_st_frame=f0_f,
                log_rms_frame=rms_f,
                phrase_raw=p_raw,
                phrase_has_pitch=hp,
                f0_knots_norm=f0_kn,
                f0_obs_mask=f0_obs,
                f0_valid_mask=f0_val,
                rms_knots_raw=rms_kn,
            )
            if tag == "continuity":
                self.continuity_items.append(utt)
            elif tag == "s2_cal":
                self.cal_items.append(utt)
                if full_train:
                    self.train_items.append(utt)
            elif tag == "s2_confirm":
                self.confirm_items.append(utt)
                if full_train:
                    self.train_items.append(utt)
            else:
                self.train_items.append(utt)

        self.prosody_stats = self._compute_prosody_stats(self.train_items)
        self._train_order_by_len = np.argsort([u.frames for u in self.train_items]).astype(np.int64)

    @staticmethod
    def _compute_prosody_stats(items: list[Stage2V3Utterance]) -> dict:
        pr = np.stack([u.phrase_raw for u in items], axis=0)
        hp = np.array([u.phrase_has_pitch for u in items], dtype=np.bool_)
        p_mean = np.zeros(3, dtype=np.float32)
        p_std = np.ones(3, dtype=np.float32)
        for c in (0, 1):
            vals = pr[hp, c]
            p_mean[c] = float(vals.mean())
            p_std[c] = float(max(vals.std(), 1e-4))
        p_mean[2] = float(pr[:, 2].mean())
        p_std[2] = float(max(pr[:, 2].std(), 1e-4))

        f0_vals = np.concatenate([u.f0_st_frame[u.voiced_frame].astype(np.float32) for u in items if u.voiced_frame.any()])
        rms_vals = np.concatenate([u.rms_knots_raw.reshape(-1) for u in items])
        return dict(
            phrase_mean=p_mean.tolist(),
            phrase_std=p_std.tolist(),
            local_f0_mean=float(f0_vals.mean()),
            local_f0_std=float(max(f0_vals.std(), 1e-4)),
            local_rms_mean=float(rms_vals.mean()),
            local_rms_std=float(max(rms_vals.std(), 1e-4)),
        )

    def manifest_identities(self) -> dict[str, str]:
        return {
            "manifest/training-records.jsonl": self.records_sha256,
            "manifest/cohorts.json": self.cohorts_sha256,
            "manifest/candidate-frontend.json": self.frontend_sha256,
            "mel_basis_100_1024": mel_basis_sha256(),
            "mel_stats_12483": mel_stats_sha256(),
            "split/full_train": str(self.full_train),
        }

    def standardize_phrase(self, raw: np.ndarray) -> np.ndarray:
        m = np.asarray(self.prosody_stats["phrase_mean"], dtype=np.float32)
        s = np.asarray(self.prosody_stats["phrase_std"], dtype=np.float32)
        return (raw - m) / s

    def standardize_rms(self, rms_raw: np.ndarray) -> np.ndarray:
        m = float(self.prosody_stats["local_rms_mean"])
        s = float(self.prosody_stats["local_rms_std"])
        return (rms_raw - m) / s

    def collate_items(
        self,
        items: list[Stage2V3Utterance],
        device: torch.device,
        rng: np.random.Generator | None = None,
        jitter_prob: float = 0.0,
    ) -> dict:
        B = len(items)
        P_max = max(len(u.phones) for u in items)
        T_max = max(u.frames for u in items)

        phones = np.zeros((B, P_max), dtype=np.int64)
        phone_mask = np.zeros((B, P_max), dtype=np.bool_)
        side_feats = np.zeros((B, P_max, SIDE_FEAT_DIM), dtype=np.float32)
        is_stress = np.zeros((B, P_max), dtype=np.bool_)
        is_sep = np.zeros((B, P_max), dtype=np.bool_)
        dur_gt = np.ones((B, P_max), dtype=np.int64)
        dur_acoustic = np.ones((B, P_max), dtype=np.int64)
        did_jitter_arr = np.zeros((B,), dtype=np.bool_)

        f0_knots_norm = np.zeros((B, P_max, 2), dtype=np.float32)
        f0_obs_mask = np.zeros((B, P_max, 2), dtype=np.bool_)
        f0_valid_mask = np.zeros((B, P_max, 2), dtype=np.bool_)
        rms_knots_std = np.zeros((B, P_max, 2), dtype=np.float32)

        phrase_raw = np.zeros((B, 3), dtype=np.float32)
        phrase_std = np.zeros((B, 3), dtype=np.float32)
        phrase_has_pitch = np.zeros((B,), dtype=np.bool_)

        mel_std = np.zeros((B, N_MELS, T_max), dtype=np.float32)
        voiced_frame = np.zeros((B, T_max), dtype=np.bool_)
        f0_st_frame = np.zeros((B, T_max), dtype=np.float32)
        frame_mask = np.zeros((B, T_max), dtype=np.bool_)
        phone_idx = np.zeros((B, T_max), dtype=np.int64)
        timing = np.zeros((B, T_max, 5), dtype=np.float32)
        word_spans: list[list[tuple[int, int]]] = []
        phone_lens = np.zeros((B,), dtype=np.int64)
        frame_lens = np.zeros((B,), dtype=np.int64)

        for b, u in enumerate(items):
            P = len(u.phones)
            T = u.frames
            phone_lens[b] = P
            frame_lens[b] = T
            phones[b, :P] = u.phones
            phone_mask[b, :P] = True
            side_feats[b, :P] = u.side_feats
            is_stress[b, :P] = u.is_stress
            is_sep[b, :P] = u.is_sep
            dur_gt[b, :P] = u.durations

            if rng is not None and jitter_prob > 0.0:
                d_ac, did_j = jitter_lexical_durations(u.phones, u.durations, rng, p_apply=jitter_prob)
            else:
                d_ac, did_j = u.durations, False
            dur_acoustic[b, :P] = d_ac
            did_jitter_arr[b] = did_j

            if did_j:
                med_f0 = float(u.phrase_raw[0])
                span_f0 = max(float(np.exp(u.phrase_raw[1])), MIN_F0_SPAN_ST)
                f0_kn, f0_obs, f0_val, rms_kn = compute_half_phone_targets_from_frames(
                    d_ac,
                    u.voiced_frame,
                    u.f0_st_frame.astype(np.float32),
                    u.log_rms_frame.astype(np.float32),
                    med_f0,
                    span_f0,
                    u.phrase_has_pitch,
                )
            else:
                f0_kn, f0_obs, f0_val, rms_kn = u.f0_knots_norm, u.f0_obs_mask, u.f0_valid_mask, u.rms_knots_raw

            f0_knots_norm[b, :P] = f0_kn
            f0_obs_mask[b, :P] = f0_obs
            f0_valid_mask[b, :P] = f0_val
            rms_knots_std[b, :P] = self.standardize_rms(rms_kn)

            phrase_raw[b] = u.phrase_raw
            phrase_std[b] = self.standardize_phrase(u.phrase_raw)
            phrase_has_pitch[b] = u.phrase_has_pitch

            mel_std[b, :, :T] = u.mel_std.astype(np.float32)
            voiced_frame[b, :T] = u.voiced_frame
            f0_st_frame[b, :T] = u.f0_st_frame.astype(np.float32)
            frame_mask[b, :T] = True
            p_idx, t_feat = build_frame_expansion_indices(d_ac)
            phone_idx[b, :T] = p_idx
            timing[b, :T] = t_feat
            word_spans.append(u.word_spans)

        return dict(
            ids=[u.id for u in items],
            phones=torch.from_numpy(phones).to(device),
            phone_mask=torch.from_numpy(phone_mask).to(device),
            phone_lens=torch.from_numpy(phone_lens).to(device),
            side_feats=torch.from_numpy(side_feats).to(device),
            is_stress=torch.from_numpy(is_stress).to(device),
            is_sep=torch.from_numpy(is_sep).to(device),
            dur_gt=torch.from_numpy(dur_gt).to(device),
            dur_acoustic=torch.from_numpy(dur_acoustic).to(device),
            did_jitter=torch.from_numpy(did_jitter_arr).to(device),
            f0_knots_norm=torch.from_numpy(f0_knots_norm).to(device),
            f0_obs_mask=torch.from_numpy(f0_obs_mask).to(device),
            f0_valid_mask=torch.from_numpy(f0_valid_mask).to(device),
            rms_knots_std=torch.from_numpy(rms_knots_std).to(device),
            phrase_raw=torch.from_numpy(phrase_raw).to(device),
            phrase_std=torch.from_numpy(phrase_std).to(device),
            phrase_has_pitch=torch.from_numpy(phrase_has_pitch).to(device),
            mel_std=torch.from_numpy(mel_std).to(device),
            voiced_frame=torch.from_numpy(voiced_frame).to(device),
            f0_st_frame=torch.from_numpy(f0_st_frame).to(device),
            frame_mask=torch.from_numpy(frame_mask).to(device),
            frame_lens=torch.from_numpy(frame_lens).to(device),
            phone_idx=torch.from_numpy(phone_idx).to(device),
            timing=torch.from_numpy(timing).to(device),
            word_spans=word_spans,
        )

    def sample_length_bucket_batch(
        self,
        rng: np.random.Generator,
        device: torch.device,
        target_frames: int = 8192,
        bucket_width: int = 256,
        jitter_prob: float = 0.15,
    ) -> dict:
        n = len(self._train_order_by_len)
        anchor = int(rng.integers(0, n))
        lo = max(0, anchor - bucket_width // 2)
        hi = min(n, lo + bucket_width)
        lo = max(0, hi - bucket_width)
        pool = self._train_order_by_len[lo:hi]

        chosen: list[Stage2V3Utterance] = []
        tot_frames = 0
        used = set()
        while tot_frames < target_frames and len(used) < len(pool):
            idx = int(pool[int(rng.integers(0, len(pool)))])
            if idx in used:
                continue
            used.add(idx)
            u = self.train_items[idx]
            if chosen and (tot_frames + u.frames) > int(target_frames * 1.15) and tot_frames >= int(target_frames * 0.75):
                break
            chosen.append(u)
            tot_frames += u.frames
        return self.collate_items(chosen, device=device, rng=rng, jitter_prob=jitter_prob)
