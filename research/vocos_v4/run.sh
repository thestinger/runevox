#!/usr/bin/env bash
# Zero-cache deterministic launcher for research.vocos_v4.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <module_leaf: train|gate|listen|verify> [args...]" >&2
  exit 2
fi
MOD="$1"
shift
PYCACHE_TMP="$(mktemp -d)"
trap 'rm -rf "$PYCACHE_TMP"' EXIT
export PYTHONPYCACHEPREFIX="$PYCACHE_TMP"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
/scratch/runevox/.venv/bin/python -B -m "research.vocos_v4.${MOD}" "$@"
