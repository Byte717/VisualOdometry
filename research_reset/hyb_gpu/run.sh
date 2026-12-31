#!/usr/bin/env bash
# VOD-E038 on the GPU machine. Commands: start --accept-licences | status | logs [NAME] [-f] | stop   (run.sh start --help)
# Python: $HYB_PY, else the existing ~/vo_max environment, else python3.10 to build one. No existing environment is changed.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -n "${HYB_PY:-}" ]; then PY="$HYB_PY"
elif [ -x "$HOME/vo_max/venv-cu128/bin/python" ]; then PY="$HOME/vo_max/venv-cu128/bin/python"
else PY="$(command -v python3.10 || command -v python3)" || { echo "no Python 3 found; set HYB_PY" >&2; exit 2; }; fi
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1
exec "$PY" -m research_reset.hyb_gpu.launch "$@"
