#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/runevox_v7_pycache}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
mkdir -p "$PYTHONPYCACHEPREFIX"
cd "$ROOT"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <track_f0|train_planner|eval_planner|train_unified|eval_v7|export|test> [args...]" >&2
  exit 2
fi
MOD="$1"
shift
PYTHON="${RUNEVOX_PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
fi
exec "$PYTHON" -B -m "research.runevox_v7.${MOD}" "$@"
