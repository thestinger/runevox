#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
if [[ -z "${PYTHONPYCACHEPREFIX:-}" ]]; then
  if [[ -d "/scratch/runevox" ]]; then
    export PYTHONPYCACHEPREFIX="/scratch/runevox/runevox_v6/.pycache"
  else
    export PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/runevox_v6_pycache"
  fi
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
mkdir -p "$PYTHONPYCACHEPREFIX"
cd "$ROOT"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <test|rung0_diag|clean_f0|train|train_unified|eval_v6|export> [args...]" >&2
  exit 2
fi
MOD="$1"
shift
PYTHON="${RUNEVOX_PYTHON:-/scratch/runevox/.venv/bin/python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
fi
exec "$PYTHON" -B -m "research.runevox_v6.${MOD}" "$@"
