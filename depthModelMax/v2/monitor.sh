#!/usr/bin/env bash
# DepthModelMax V2: live, read-only dashboard of the three architecture experiments, the queue, and the GPUs.
#
#   ./monitor.sh             refreshes every 2 s; q / Esc / Ctrl+C close it (training keeps running)
#   ./monitor.sh --once      print one plain-text frame (debugging, logs, non-interactive shells)
#   ./monitor.sh --ascii     no box-drawing / block characters
#
# It never loads checkpoints, never writes files, and never starts or stops anything.
set -euo pipefail
if [ -z "${BASH_VERSION:-}" ]; then
  echo "monitor.sh: run it with bash (./monitor.sh)" >&2
  exit 2
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
venv="${MAX_VENV:-$HOME/vo_max/venv-cu128}"
if [ -x "$venv/bin/python" ]; then
  py="$venv/bin/python"
else
  py="$(command -v python3 || true)"      # the dashboard needs only the standard library
fi
if [ -z "$py" ]; then
  echo "monitor.sh: no Python 3 found" >&2
  exit 2
fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
exec "$py" -m depthModelMax.v2.cli watch --experiments "$@"
