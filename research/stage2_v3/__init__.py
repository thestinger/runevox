"""RuneVox Stage 2 v3: 1-Pass Deterministic Causal Source-Filter Acoustic Generator with Centered YIN, Continuous Voicing, Standalone Frozen Planner, and Frozen-v4 Paired + Adversarial Sharpening.

Freezes and hashes all 10 package modules at package import time so executing code always matches
the recorded checkpoint code identities.
"""
import hashlib
import importlib.abc
import importlib.machinery
from pathlib import Path
import sys

CODE_FILES = (
    "__init__.py",
    "features.py",
    "data.py",
    "model.py",
    "losses.py",
    "checkpoint.py",
    "train.py",
    "eval_pilot.py",
    "verify.py",
    "listen.py",
)

_PKG_DIR = Path(__file__).resolve().parent
_FROZEN_SOURCES: dict[str, bytes] = {}
IMPORT_CODE_HASHES: dict[str, str] = {}

for _name in CODE_FILES:
    _path = _PKG_DIR / _name
    if _path.exists():
        _raw = _path.read_bytes()
        _FROZEN_SOURCES[_name] = _raw
        IMPORT_CODE_HASHES[f"code/{_name}"] = hashlib.sha256(_raw).hexdigest()

if (_PKG_DIR / "__pycache__").exists() and not sys.pycache_prefix:
    raise RuntimeError("Local __pycache__ present without isolated PYTHONPYCACHEPREFIX; launch via research/stage2_v3/run.sh")

if "__init__.py" in _FROZEN_SOURCES:
    _exec_code = sys._getframe().f_code
    if _exec_code != compile(_FROZEN_SOURCES["__init__.py"], _exec_code.co_filename, "exec", dont_inherit=True):
        raise RuntimeError("Executing __init__.py bytecode does not match hashed source on disk (stale .pyc)")


class _FrozenSourceLoader(importlib.abc.SourceLoader):
    def __init__(self, mod_name: str, filename: str, source_bytes: bytes):
        self.mod_name = mod_name
        self.filename = filename
        self.source_bytes = source_bytes

    def get_filename(self, fullname: str) -> str:
        return self.filename

    def get_data(self, path: str) -> bytes:
        return self.source_bytes

    def path_stats(self, path: str) -> dict:
        raise OSError("bytecode cache disabled for frozen Stage 2 v3 package sources")


class _FrozenPackageFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):
        prefix = f"{__name__}."
        if not fullname.startswith(prefix):
            return None
        rel = fullname[len(prefix) :]
        if "." in rel:
            return None
        fname = f"{rel}.py"
        if fname not in _FROZEN_SOURCES:
            return None
        fpath = str(_PKG_DIR / fname)
        return importlib.machinery.ModuleSpec(fullname, _FrozenSourceLoader(fullname, fpath, _FROZEN_SOURCES[fname]), origin=fpath)


if not any(isinstance(f, _FrozenPackageFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _FrozenPackageFinder())
