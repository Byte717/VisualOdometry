#!/usr/bin/env bash
# Start V5 preparation in its own session. See monitor_v5.sh for progress.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo 'Usage: ./scripts/prepare_v5.sh [--gpus 0,1] [--max-download-gib 160] [--no-optional-baselines]'
  exit 0
fi
[[ "$(uname -s)" == Linux ]] || { echo 'V5 preparation requires Linux and CUDA.' >&2; exit 2; }
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
export MAX_VENV="${MAX_VENV:-$MAX_HOME/venv-cu128}"
export HF_HOME="${HF_HOME:-$MAX_HOME/hf_cache}" TORCH_HOME="${TORCH_HOME:-$MAX_HOME/torch_cache}"
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
py="$MAX_VENV/bin/python"
if [[ ! -x "$py" ]]; then
  py="$(command -v "${PYTHON:-python3}")"
fi
exec "$py" -m depthModelMax.v5.launch prepare "$@"
