"""Atomic same-filesystem checkpointing for Stage 1 v4 training."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import random
import re
import shutil
import uuid

import numpy as np
import torch

from . import IMPORT_CODE_HASHES
from . import data as _data
from .data import file_hash, read_json
from .features import mel_basis_sha256, mel_stats_sha256

SCHEMA = "vocos-v4-ckpt-1"
GEN_RE = re.compile(r"step-[0-9]{7}-[0-9a-f]{16}")
STAGING_RE = re.compile(r"\.staging-[0-9a-f]{16}")
PTR_RE = re.compile(r"\.current-[0-9a-f]{16}")

IMPORT_CODE_IDENTITIES: dict[str, str] = {
    **IMPORT_CODE_HASHES,
    "mel_basis_100_1024": mel_basis_sha256(1024, 100),
    "mel_stats_12483": mel_stats_sha256(),
}


def fsync_dir(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_write(path: Path, fn):
    with path.open("xb") as f:
        fn(f)
        f.flush()
        os.fsync(f.fileno())


def capture_identities(manifest_identities: dict[str, str] | None = None) -> dict[str, str]:
    out = dict(IMPORT_CODE_IDENTITIES)
    if manifest_identities is not None:
        out["manifest/training-records.jsonl"] = manifest_identities["manifest/training-records.jsonl"]
        out["manifest/cohorts.json"] = manifest_identities["manifest/cohorts.json"]
    else:
        out["manifest/training-records.jsonl"] = file_hash(_data.SEAL / "training-records.jsonl")
        out["manifest/cohorts.json"] = file_hash(_data.SEAL / "cohorts.json")
    return out


@contextmanager
def writer_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _cpu_tree(v):
    if isinstance(v, torch.Tensor):
        return v.detach().to("cpu", copy=True)
    if isinstance(v, dict):
        return {k: _cpu_tree(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_cpu_tree(x) for x in v)
    return v


def capture_rng(np_rng: np.random.Generator) -> dict:
    np_legacy = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy_legacy=(np_legacy[0], torch.from_numpy(np_legacy[1].copy()), int(np_legacy[2]), int(np_legacy[3]), float(np_legacy[4])),
        numpy_gen=np_rng.bit_generator.state,
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(rng: dict, np_rng: np.random.Generator):
    random.setstate(rng["python"])
    alg, keys, pos, has_g, cached = rng["numpy_legacy"]
    np.random.set_state((alg, keys.numpy(), pos, has_g, cached))
    np_rng.bit_generator.state = rng["numpy_gen"]
    torch.set_rng_state(rng["torch_cpu"])
    if torch.cuda.is_available() and rng["torch_cuda"]:
        torch.cuda.set_rng_state_all(rng["torch_cuda"])


def publish(root: Path, state: dict, pin_name: str | None = None, keep_latest: int = 2) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    step = int(state["step"])
    with (root / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ptr = root / "CURRENT"
        cur = read_json(ptr) if ptr.exists() else {"pins": {}, "latest": []}
        uid = uuid.uuid4().hex[:16]
        name = f"step-{step:07d}-{uid}"
        staging = root / f".staging-{uid}"
        staging.mkdir()
        durable_write(staging / "state.pt", lambda f: torch.save(state, f))
        state_path = staging / "state.pt"
        receipt = dict(
            schema=SCHEMA,
            generation=name,
            step=step,
            bytes=state_path.stat().st_size,
            sha256=file_hash(state_path),
        )
        receipt_bytes = (json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n").encode()
        durable_write(staging / "receipt.json", lambda f: f.write(receipt_bytes))
        fsync_dir(staging)
        staging.rename(root / name)
        fsync_dir(root)

        pins = dict(cur["pins"])
        latest = list(cur["latest"])
        if pin_name:
            pins[pin_name] = name
        else:
            latest = (latest + [name])[-keep_latest:]
        new_ptr = dict(generation=name, pins=pins, latest=latest)
        ptr_bytes = (json.dumps(new_ptr, sort_keys=True, allow_nan=False) + "\n").encode()
        tmp_ptr = root / f".current-{uid}"
        durable_write(tmp_ptr, lambda f: f.write(ptr_bytes))
        os.replace(tmp_ptr, ptr)
        fsync_dir(root)

        live = {name, *pins.values(), *latest}
        for p in root.iterdir():
            if (GEN_RE.fullmatch(p.name) and p.name not in live) or STAGING_RE.fullmatch(p.name):
                shutil.rmtree(p)
            elif PTR_RE.fullmatch(p.name):
                p.unlink()
        fsync_dir(root)
    return root / name


def _split_selection(path: Path) -> tuple[Path, str | None]:
    path = Path(path)
    if path.name in ("state.pt", "receipt.json", "CURRENT"):
        path = path.parent
    if path.is_dir() and (path / "CURRENT").exists():
        return path, None
    if (path.parent / "CURRENT").exists():
        return path.parent, path.name
    raise ValueError(f"Not a valid checkpoint path: {path}")


def _resolve_locked(root: Path, requested: str | None) -> str:
    cur = read_json(root / "CURRENT")
    if requested is None:
        return cur["generation"]
    name = cur["pins"].get(requested, requested)
    live = {cur["generation"], *cur["pins"].values(), *cur["latest"]}
    if name not in live:
        raise ValueError(f"Uncommitted or unknown generation: {requested}")
    return name


def resolve_generation(path: Path) -> tuple[Path, str]:
    root, requested = _split_selection(path)
    with (root / ".publish.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        return root, _resolve_locked(root, requested)


def has_pin_at_step(root: Path, pin_name: str, step: int) -> bool:
    root = Path(root)
    if not (root / "CURRENT").exists():
        return False
    with (root / ".publish.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        cur = read_json(root / "CURRENT")
        gen = cur.get("pins", {}).get(pin_name)
        if not gen:
            return False
        receipt_path = root / gen / "receipt.json"
        if not receipt_path.exists():
            return False
        receipt = read_json(receipt_path)
        return receipt.get("schema") == SCHEMA and receipt.get("generation") == gen and receipt.get("step") == step


def checkpoint_state_sha256(path: Path) -> str:
    root, requested = _split_selection(path)
    with (root / ".publish.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        name = _resolve_locked(root, requested)
        gen_dir = root / name
        receipt = read_json(gen_dir / "receipt.json")
        state_file = gen_dir / "state.pt"
        if receipt["schema"] != SCHEMA or receipt["generation"] != name:
            raise ValueError("Checkpoint receipt schema/generation mismatch")
        actual = file_hash(state_file)
        if state_file.stat().st_size != receipt["bytes"] or actual != receipt["sha256"]:
            raise ValueError("Checkpoint state.pt hash/size mismatch")
        return actual


def load_checkpoint_with_sha256(
    path: Path, verify_code: bool = False, expected_identities: dict[str, str] | None = None
) -> tuple[dict, str]:
    root, requested = _split_selection(path)
    with (root / ".publish.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        name = _resolve_locked(root, requested)
        gen_dir = root / name
        receipt = read_json(gen_dir / "receipt.json")
        state_file = gen_dir / "state.pt"
        if receipt["schema"] != SCHEMA or receipt["generation"] != name:
            raise ValueError("Checkpoint receipt schema/generation mismatch")
        actual_sha = file_hash(state_file)
        if state_file.stat().st_size != receipt["bytes"] or actual_sha != receipt["sha256"]:
            raise ValueError("Checkpoint state.pt hash/size mismatch")
        state = torch.load(state_file, weights_only=True, map_location="cpu")
        if state["schema"] != SCHEMA or state["step"] != receipt["step"]:
            raise ValueError("Checkpoint payload schema/step mismatch")
        if verify_code:
            exp = expected_identities if expected_identities is not None else capture_identities()
            if state.get("identities") != exp:
                raise ValueError("Code, mel-basis, mel-stats, or manifest identity drift on resume")
        return state, actual_sha


def load_checkpoint(
    path: Path, verify_code: bool = False, expected_identities: dict[str, str] | None = None
) -> dict:
    state, _ = load_checkpoint_with_sha256(path, verify_code=verify_code, expected_identities=expected_identities)
    return state
