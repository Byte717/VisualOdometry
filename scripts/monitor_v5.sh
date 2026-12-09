#!/usr/bin/env bash
# Read-only watch of preparation, active workers, results, and failures.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
py="${MAX_VENV:-$MAX_HOME/venv-cu128}/bin/python"
if [[ ! -x "$py" ]]; then
  py="$(command -v python3)"
fi
exec "$py" -m depthModelMax.v5.launch monitor "$@"
