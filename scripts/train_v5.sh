#!/usr/bin/env bash
# Detach before preparation, preflight, or training.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo 'Usage: ./scripts/train_v5.sh [--hours 72|120|168] [--gpus 0,1] [--max-download-gib 160] [--no-optional-baselines]'
  echo '       ./scripts/train_v5.sh --resume-final   Recover evaluation of the frozen selection within the original budget'
  echo '       ./scripts/train_v5.sh stop'
  exit 0
fi
[[ "$(uname -s)" == Linux ]] || { echo 'V5 training requires Linux and CUDA.' >&2; exit 2; }
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
export MAX_VENV="${MAX_VENV:-$MAX_HOME/venv-cu128}"
export HF_HOME="${HF_HOME:-$MAX_HOME/hf_cache}" TORCH_HOME="${TORCH_HOME:-$MAX_HOME/torch_cache}"
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
py="$MAX_VENV/bin/python"
if [[ ! -x "$py" ]]; then
  py="$(command -v "${PYTHON:-python3}")"
fi
if [[ "${1:-}" == "stop" ]]; then
  exec "$py" -m depthModelMax.v5.launch "$@"
fi
exec "$py" -m depthModelMax.v5.launch start "$@"
