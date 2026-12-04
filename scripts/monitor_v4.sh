#!/usr/bin/env bash
# Read-only V4 startup and campaign monitor. Ctrl-C closes it without stopping training.
if [ -z "${BASH_VERSION:-}" ]; then echo "monitor_v4.sh: run it with bash" >&2; exit 2; fi
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
venv="${MAX_VENV:-$MAX_HOME/venv-cu128}"
if [ -x "$venv/bin/python" ]; then
  py="$venv/bin/python"
else
  py="$(command -v python3 || true)"
fi
if [ -z "$py" ]; then echo "monitor_v4.sh: no Python 3 found" >&2; exit 2; fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
exec "$py" -m depthModelMax.v4.launch monitor "$@"
