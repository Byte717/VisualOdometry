#!/usr/bin/env bash
# DepthModelMax V3: live, read-only dashboard of the three architecture experiments, the queue and the GPUs.
#
#   ./scripts/monitor_v3.sh            refreshes every 2 s; q / Esc / Ctrl+C close it (training keeps running)
#   ./scripts/monitor_v3.sh --once     one plain-text frame (logs, scripts, non-interactive shells)
#   ./scripts/monitor_v3.sh --ascii    no box-drawing / block characters
#
# It never loads checkpoints, never writes files, never takes locks and never starts or stops anything.
if [ -z "${BASH_VERSION:-}" ]; then echo "monitor_v3.sh: run it with bash (./scripts/monitor_v3.sh)" >&2; exit 2; fi
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
venv="${MAX_VENV:-$MAX_HOME/venv-cu128}"
if [ -x "$venv/bin/python" ]; then
  py="$venv/bin/python"
else
  py="$(command -v python3 || true)"          # the dashboard needs only the standard library
fi
if [ -z "$py" ]; then echo "monitor_v3.sh: no Python 3 found" >&2; exit 2; fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
exec "$py" -m depthModelMax.v3.monitor "$@"
