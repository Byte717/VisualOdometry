#!/usr/bin/env bash
# DepthModelMax V3 (Scale-Geometry Token Transformer): the one command for the three V3 experiments.
#
#   ./scripts/train_v3.sh                            preflight, tests, GPU checks, benchmark, plan, start; then exits
#   ./scripts/train_v3.sh --check                    platform / GPU / data checks only (starts nothing)
#   ./scripts/train_v3.sh --status                   summary of the running experiment
#   ./scripts/train_v3.sh --authorize-extra-hours H  explicitly extend the running 20-hour budget by H hours
#
# Safe to run again at any time: an existing experiment is never re-planned, reset, duplicated or extended; a
# dead scheduler is restarted and resumes interrupted runs from their checkpoints under the original deadline.
# Training continues after you log out. Watch it with ./scripts/monitor_v3.sh
# Environment: $MAX_VENV (default ~/vo_max/venv-cu128), $MAX_HOME (default ~/vo_max). Nothing is downloaded.
if [ -z "${BASH_VERSION:-}" ]; then echo "train_v3.sh: run it with bash (./scripts/train_v3.sh)" >&2; exit 2; fi
set -euo pipefail
case "$(uname -s)" in
  Linux) ;;
  Darwin)
    echo "train_v3.sh: refusing to train on macOS: this machine is for editing code only." >&2
    echo "             Push, pull on the Lambda workstation, and run ./scripts/train_v3.sh there." >&2
    exit 2 ;;
  *)
    echo "train_v3.sh: unsupported operating system $(uname -s); GPU training needs the Linux workstation." >&2
    exit 2 ;;
esac
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
venv="${MAX_VENV:-$MAX_HOME/venv-cu128}"
py="$venv/bin/python"
if [ ! -x "$py" ]; then
  echo "train_v3.sh: no Python at $py. Set MAX_VENV, or create the environment with ./scripts/max setup." >&2
  exit 2
fi
export MAX_VENV="$venv"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$MAX_HOME/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$MAX_HOME/torch_cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
cd "$repo"
exec "$py" -m depthModelMax.v3.launch "$@"
