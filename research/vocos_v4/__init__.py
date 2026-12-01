"""Stage 1 v4 Vocoder: Hybrid Mel-ConvNeXt + SnakeBeta-MRF + 16-pt iSTFT (`snake_base` vs `snake_harm`).

Freezes and hashes all 11 package modules at package import time so executing code always matches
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
    "model.py",
    "discriminators.py",
    "losses.py",
    "data.py",
    "checkpoint.py",
    "audit.py",
    "gate.py",
    "train.py",
    "listen.py",
)

_PKG_DIR = Path(__file__).resolve().parent
_FROZEN_SOURCES: dict[str, bytes] = {}
IMPORT_CODE_HASHES: dict[str, str] = {}

for _name in CODE_FILES:
    _raw = (_PKG_DIR / _name).read_bytes()
    _FROZEN_SOURCES[_name] = _raw
    IMPORT_CODE_HASHES[f"code/{_name}"] = hashlib.sha256(_raw).hexdigest()

if (_PKG_DIR / "__pycache__").exists() and not sys.pycache_prefix:
    raise RuntimeError("Local __pycache__ present without isolated PYTHONPYCACHEPREFIX; launch via research/vocos_v4/run.sh")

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


class _FrozenPackageFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path, target=None):
        prefix = f"{__name__}."
        if not fullname.startswith(prefix):
            return None
        leaf = fullname[len(prefix) :]
        if "." in leaf:
            return None
        fname = f"{leaf}.py"
        if fname not in _FROZEN_SOURCES:
            return None
        loader = _FrozenSourceLoader(fullname, str(_PKG_DIR / fname), _FROZEN_SOURCES[fname])
        spec = importlib.machinery.ModuleSpec(fullname, loader, origin=str(_PKG_DIR / fname))
        spec.has_location = True
        return spec


if not any(isinstance(f, _FrozenPackageFinder) and getattr(f, "_pkg", None) == __name__ for f in sys.meta_path):
    _finder = _FrozenPackageFinder()
    _finder._pkg = __name__
    sys.meta_path.insert(0, _finder)
