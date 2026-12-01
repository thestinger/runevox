"""Atomic generation-based checkpointing and identity verification for Stage 2 v3."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile

import numpy as np
import torch

from . import IMPORT_CODE_HASHES

SCHEMA = "runevox-stage2-v3-ckpt-v1"
GEN_RE = re.compile(r"^gen_(\d{6})_step_(\d{7})$")
PTR_RE = re.compile(r"^(gen_\d{6}_step_\d{7}|best_planner|pilot_g0|pilot_g1|pilot_\d{6}|final)$")


def _cpu_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_tree(v) for v in obj)
    return obj


def _fsync_dir(path: Path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def writer_lock(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".writer.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RuntimeError(f"Another Stage 2 v3 trainer holds {lock_path}") from exc
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def capture_identities(manifest_identities: dict[str, str] | None = None) -> dict[str, str]:
    ident = dict(IMPORT_CODE_HASHES)
    if manifest_identities:
        ident.update(manifest_identities)
    return ident


def capture_rng(
    np_rng: np.random.Generator,
    wave_np_rng: np.random.Generator | None = None,
) -> dict:
    return dict(
        python=random.getstate(),
        numpy_legacy=np.random.get_state(),
        numpy_gen=np_rng.bit_generator.state,
        torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        wave_numpy_gen=None if wave_np_rng is None else wave_np_rng.bit_generator.state,
    )


def restore_rng(
    saved_rng: dict,
    np_rng: np.random.Generator,
    wave_np_rng: np.random.Generator | None = None,
):
    random.setstate(saved_rng["python"])
    np.random.set_state(saved_rng["numpy_legacy"])
    np_rng.bit_generator.state = saved_rng["numpy_gen"]
    torch.set_rng_state(saved_rng["torch_cpu"])
    if torch.cuda.is_available() and saved_rng["torch_cuda"]:
        torch.cuda.set_rng_state_all(saved_rng["torch_cuda"])
    if wave_np_rng is not None and saved_rng.get("wave_numpy_gen") is not None:
        wave_np_rng.bit_generator.state = saved_rng["wave_numpy_gen"]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(run_dir: Path, step: int, payload: dict, pin_name: str | None = None, keep_last: int = 4) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p.name for p in run_dir.iterdir() if p.is_dir() and GEN_RE.match(p.name))
    next_gen = (int(GEN_RE.match(existing[-1]).group(1)) + 1) if existing else 1
    gen_name = f"gen_{next_gen:06d}_step_{step:07d}"

    staging = Path(tempfile.mkdtemp(dir=run_dir, prefix=f".staging_{gen_name}_"))
    state_file = staging / "state.pt"
    torch.save(_cpu_tree(payload), state_file)
    with state_file.open("rb") as f:
        os.fsync(f.fileno())
    state_sha = _sha256_file(state_file)
    meta = dict(
        schema=SCHEMA,
        generation=gen_name,
        step=int(step),
        state_sha256=state_sha,
        identities=payload["identities"],
    )
    meta_file = staging / "meta.json"
    meta_file.write_text(json.dumps(meta, indent=2) + "\n")
    with meta_file.open("rb") as f:
        os.fsync(f.fileno())
    _fsync_dir(staging)

    gen_dir = run_dir / gen_name
    os.rename(staging, gen_dir)
    _fsync_dir(run_dir)

    if pin_name is not None:
        pin_tmp = run_dir / f".tmp_pin_{pin_name}"
        if pin_tmp.exists() or pin_tmp.is_symlink():
            pin_tmp.unlink()
        os.symlink(gen_name, pin_tmp)
        os.replace(pin_tmp, run_dir / pin_name)
        _fsync_dir(run_dir)

    cur_tmp = run_dir / ".tmp_CURRENT"
    cur_tmp.write_text(gen_name + "\n")
    with cur_tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(cur_tmp, run_dir / "CURRENT")
    _fsync_dir(run_dir)

    pinned = set()
    for p in run_dir.iterdir():
        if p.is_symlink():
            pinned.add(os.readlink(p))
    gens = sorted(p.name for p in run_dir.iterdir() if p.is_dir() and GEN_RE.match(p.name))
    for old in gens[:-keep_last]:
        if old != gen_name and old not in pinned:
            old_dir = run_dir / old
            for child in old_dir.iterdir():
                child.unlink()
            old_dir.rmdir()
    _fsync_dir(run_dir)
    return gen_dir


def resolve_checkpoint(path: Path) -> Path:
    if path.is_file() and path.name == "CURRENT":
        target = path.read_text().strip()
        if not PTR_RE.match(target):
            raise ValueError(f"Invalid CURRENT pointer: {target!r}")
        return (path.parent / target).resolve()
    if (path / "CURRENT").is_file() and not (path / "meta.json").is_file():
        target = (path / "CURRENT").read_text().strip()
        if not PTR_RE.match(target):
            raise ValueError(f"Invalid CURRENT pointer: {target!r}")
        return (path / target).resolve()
    return path.resolve()


def load_checkpoint_with_sha256(
    path: Path,
    verify_code: bool = True,
    expected_identities: dict[str, str] | None = None,
) -> tuple[dict, str]:
    gen_dir = resolve_checkpoint(path)
    meta = json.loads((gen_dir / "meta.json").read_text())
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"Unexpected checkpoint schema: {meta.get('schema')!r}")
    state_file = gen_dir / "state.pt"
    actual_sha = _sha256_file(state_file)
    if actual_sha != meta["state_sha256"]:
        raise ValueError(f"Corrupt checkpoint {gen_dir}: sha mismatch")
    ident = meta["identities"]
    if verify_code:
        for k, v in IMPORT_CODE_HASHES.items():
            if ident.get(k) != v:
                raise ValueError(f"Code identity mismatch for {k}: saved={ident.get(k)} current={v}")
    if expected_identities:
        for k, v in expected_identities.items():
            if ident.get(k) != v:
                raise ValueError(f"Identity mismatch for {k}: saved={ident.get(k)} expected={v}")
    state = torch.load(state_file, map_location="cpu", weights_only=False)
    return state, actual_sha
