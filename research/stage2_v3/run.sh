#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="/scratch/runevox/stage2_v3/.pycache"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
mkdir -p "$PYTHONPYCACHEPREFIX"
cd "$ROOT"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <train|eval_pilot|verify|listen> [args...]" >&2
  exit 2
fi
MOD="$1"
shift
exec /scratch/runevox/.venv/bin/python -B -m "research.stage2_v3.${MOD}" "$@"
