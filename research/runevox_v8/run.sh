#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/runevox_pycache}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [ -n "${RUNEVOX_PYTHON:-}" ]; then
  PY="${RUNEVOX_PYTHON}"
elif [ -x "/scratch/runevox/.venv/bin/python" ]; then
  PY="/scratch/runevox/.venv/bin/python"
else
  PY="python3"
fi
if [ $# -lt 1 ]; then
  echo "Usage: $0 <module_name> [args...]" >&2
  exit 2
fi
MOD="$1"
shift
exec "$PY" -m "research.runevox_v8.${MOD}" "$@"
