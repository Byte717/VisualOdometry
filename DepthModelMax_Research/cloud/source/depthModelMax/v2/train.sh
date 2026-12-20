#!/usr/bin/env bash
# DepthModelMax V2: one command for the three architecture experiments (Lambda workstation, Linux + 2 GPUs).
#
#   ./train.sh                    preflight, hand-over from the old runs, GPU checks, start + queue; exits
#   ./train.sh --dry-run          phase-1 checks and planned actions only (stops and starts nothing)
#   ./train.sh --hours 36         planned hours per experiment for the first plan
#   ./train.sh --with-control     also queue query_control (historical decoder + shared new settings)
#   ./train.sh --restore-legacy   resume query_teacher (GPU 0) and query_teacher_v2 (GPU 1) instead
#
# Safe to run again at any time: running or finished experiments are never restarted or reset, and a
# crashed queue supervisor is restarted. Training keeps running after you log out. Watch: ./monitor.sh
set -euo pipefail
if [ -z "${BASH_VERSION:-}" ]; then
  echo "train.sh: run it with bash (./train.sh)" >&2
  exit 2
fi
case "$(uname -s)" in
  Linux) ;;
  Darwin)
    echo "train.sh: refusing to train on macOS: this machine is for editing code only." >&2
    echo "          Push, pull on the Lambda workstation, and run ./depthModelMax/v2/train.sh there." >&2
    exit 2 ;;
  *)
    echo "train.sh: unsupported operating system $(uname -s); GPU training needs the Linux workstation." >&2
    exit 2 ;;
esac
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$here/../.." && pwd -P)"
venv="${MAX_VENV:-$HOME/vo_max/venv-cu128}"
py="$venv/bin/python"
if [ ! -x "$py" ]; then
  echo "train.sh: no Python at $py. Set MAX_VENV, or create the environment with ./scripts/max setup." >&2
  exit 2
fi
# shellcheck disable=SC1091
source "$venv/bin/activate"
export MAX_VENV="$venv"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$repo"
exec "$py" -m depthModelMax.v2.orchestrate "$@"
