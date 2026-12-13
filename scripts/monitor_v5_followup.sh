#!/usr/bin/env bash
# Read-only live dashboard for the detached V5 follow-up.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
max_root="${MAX_HOME:-$HOME/vo_max}"
py="${MAX_VENV:-$max_root/venv-cu128}/bin/python"
if [[ ! -x "$py" ]]; then
  py="$(command -v python3)"
fi
exec "$py" -B "$here/monitor_v5_followup.py" "$@"
