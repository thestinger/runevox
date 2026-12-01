"""Dataset loader and in-RAM cache for Stage 1 v4 training and validation."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
import torch

from .features import HOP_LENGTH, SAMPLE_RATE, periodic_hann, slaney_mel_basis, waveform_to_mel

ROOT = Path(__file__).resolve().parents[2]
SEAL = ROOT / "data/recurrent_exploration/fresh-latent-v219/gate0/stage-a/final-seal"
RUNS = Path("/scratch/runevox/vocos_v4")


def read_json(path: Path):
    return json.loads(Path(path).read_bytes())


def file_hash(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_wav_pcm16(path: Path, expected_samples: int | None = None) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        ch, sw, sr, n = w.getparams()[:4]
        if (ch, sw, sr) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"Unexpected WAV format {path}: {(ch, sw, sr)}")
        if expected_samples is not None and n != expected_samples:
            raise ValueError(f"Unexpected sample count {path}: {n} != {expected_samples}")
        return np.frombuffer(w.readframes(n), dtype="<i2").copy()


@dataclass
class Utterance:
    id: str
    pcm16: np.ndarray
    mel: torch.Tensor
    frames: int


class VocosCorpus:
    """In-RAM corpus cache of PCM16 waveforms and whole-utterance 100-bin Slaney mels."""

    def __init__(self, split: str = "training", preload: bool = True, workers: int = 12, verify_hashes: bool = True):
        if split not in ("training", "validation"):
            raise ValueError(f"Invalid split {split!r}")
        self.split = split
        records_bytes = (SEAL / "training-records.jsonl").read_bytes()
        cohorts_bytes = (SEAL / "cohorts.json").read_bytes()
        self.records_sha256 = hashlib.sha256(records_bytes).hexdigest()
        self.cohorts_sha256 = hashlib.sha256(cohorts_bytes).hexdigest()
        all_rows = [json.loads(line) for line in records_bytes.splitlines()]
        cohorts = json.loads(cohorts_bytes)
        self.reserved_test_ids = {r["id"] for r in cohorts["reconstruction"]}
        self.rows = [r for r in all_rows if r["split"] == split]
        if split == "training" and len(self.rows) != 12483:
            raise ValueError(f"Expected 12483 training records, got {len(self.rows)}")
        if split == "validation" and len(self.rows) != 16:
            raise ValueError(f"Expected 16 validation records, got {len(self.rows)}")
        overlap = {r["id"] for r in self.rows} & self.reserved_test_ids
        if overlap:
            raise ValueError(f"Split leakage with reserved reconstruction test set: {overlap}")
        self.verify_hashes = verify_hashes
        self._mel_basis = slaney_mel_basis(device="cpu")
        self._window = periodic_hann(device="cpu")
        self.items: list[Utterance] = []
        if preload:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                self.items = list(pool.map(self._load_row, self.rows))

    def _load_row(self, row: dict) -> Utterance:
        path = ROOT / row["wav"]
        if self.verify_hashes and file_hash(path) != row["wav_sha256"]:
            raise ValueError(f"WAV hash mismatch for {row['id']}")
        pcm = load_wav_pcm16(path, expected_samples=row["samples"])
        t = len(pcm) // HOP_LENGTH
        if t != row["frames"] or t < 32:
            raise ValueError(f"Frame count mismatch for {row['id']}: {t} vs {row['frames']}")
        wav = torch.from_numpy(pcm.astype(np.float32) / np.float32(32768.0))
        mel = waveform_to_mel(wav, mel_basis=self._mel_basis, window=self._window, n_frames=t)
        if not torch.isfinite(mel).all():
            raise ValueError(f"Nonfinite mel for {row['id']}")
        return Utterance(id=row["id"], pcm16=pcm, mel=mel.contiguous(), frames=t)

    def ensure_loaded(self, idx: int) -> Utterance:
        if self.items:
            return self.items[idx]
        return self._load_row(self.rows[idx])

    def sample_batch(
        self,
        batch_size: int,
        scored_frames: int,
        rng: np.random.Generator,
        device: torch.device,
        left_ctx: int = 68,
        right_ctx: int = 1,
    ) -> dict:
        """Sample batch_size utterances (~10% start, ~10% end, ~80% interior) with exact 68/1 context."""
        n_items = len(self.items) if self.items else len(self.rows)
        mels, targets, core_starts, ids = [], [], [], []
        while len(mels) < batch_size:
            idx = int(rng.integers(0, n_items))
            utt = self.ensure_loaded(idx)
            t = utt.frames
            if t < scored_frames:
                continue
            mode = float(rng.random())
            if mode < 0.10:
                s = 0
            elif mode < 0.20:
                s = t - scored_frames
            else:
                s = int(rng.integers(0, t - scored_frames + 1))
            left = max(0, s - left_ctx)
            right = min(t, s + scored_frames + right_ctx)
            mel_crop = utt.mel[:, left:right]
            wav_crop = utt.pcm16[s * HOP_LENGTH : (s + scored_frames) * HOP_LENGTH].astype(np.float32) / np.float32(32768.0)
            mels.append(mel_crop)
            targets.append(torch.from_numpy(wav_crop))
            core_starts.append(s - left)
            ids.append(utt.id)

        target_tensor = torch.stack(targets, dim=0).unsqueeze(1).to(device, non_blocking=True)
        groups: dict[int, list[int]] = {}
        for i, m in enumerate(mels):
            groups.setdefault(m.shape[-1], []).append(i)
        packed_groups = []
        for length in sorted(groups):
            idxs = groups[length]
            packed_groups.append(
                dict(
                    length=length,
                    indices=torch.tensor(idxs, dtype=torch.int64, device=device),
                    mel=torch.stack([mels[i] for i in idxs], dim=0).to(device, non_blocking=True),
                    core_starts=[core_starts[i] for i in idxs],
                )
            )
        return dict(target=target_tensor, groups=packed_groups, scored_frames=scored_frames, ids=ids)
