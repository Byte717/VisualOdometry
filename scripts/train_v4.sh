#!/usr/bin/env bash
# DepthModelMax V4 (GPSD, autonomous metric-depth campaign): the one launcher.
#
#   ./scripts/train_v4.sh                 check/run preflight, then start the campaign in the background
#   ./scripts/monitor_v4.sh               watch startup and campaign progress
#   ./scripts/train_v4.sh setup           verify the existing environment and pinned MoGe source; no installation
#   ./scripts/train_v4.sh audit           dataset caches + split manifest + leakage proof
#   ./scripts/train_v4.sh prepare [...]   bounded dataset / checkpoint downloads (--models all, --dry-run)
#   ./scripts/train_v4.sh benchmark       pretrained baselines on development validation
#   ./scripts/train_v4.sh preflight       cheap GPU checks that must pass before a campaign
#   ./scripts/train_v4.sh run [...]       start or resume the campaign (detached; survives SSH disconnects)
#   ./scripts/train_v4.sh status | stop | export | report
#
# Safe under tmux and over SSH: `run` starts a detached supervisor (own session); a second `run` never starts a second
# campaign (the supervisor holds an exclusive lock). Environment: $MAX_VENV (default ~/vo_max/venv-cu128), $MAX_HOME
# (default ~/vo_max). Startup prepares missing MoGe source and runtime dependencies while protecting installed
# versions, and downloads only missing required MoGe checkpoints; it never downloads datasets or replaces PyTorch.
if [ -z "${BASH_VERSION:-}" ]; then echo "train_v4.sh: run it with bash (./scripts/train_v4.sh)" >&2; exit 2; fi
set -euo pipefail
case "$(uname -s)" in
  Linux) ;;
  Darwin)
    echo "train_v4.sh: refusing to run on macOS: this machine is for editing code only." >&2
    echo "             Push, pull on the Lambda workstation, and run ./scripts/train_v4.sh there." >&2
    exit 2 ;;
  *) echo "train_v4.sh: unsupported operating system $(uname -s)." >&2; exit 2 ;;
esac
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
venv="${MAX_VENV:-$MAX_HOME/venv-cu128}"
py="$venv/bin/python"
if [ ! -x "$py" ]; then
  echo "train_v4.sh: no Python at $py. Set MAX_VENV, or create the environment with ./scripts/max setup." >&2
  exit 2
fi
export MAX_VENV="$venv"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$MAX_HOME/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-$MAX_HOME/torch_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
cd "$repo"
cmd="${1:-}"
if [ -z "$cmd" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  exec "$py" -m depthModelMax.v4.launch start
fi
if [ "$cmd" = "-h" ] || [ "$cmd" = "--help" ]; then exec "$py" -m depthModelMax.v4.cli --help; fi
shift
case "$cmd" in
  run)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    if [ "$#" -eq 0 ]; then exec "$py" -m depthModelMax.v4.launch start; fi
    exec "$py" -m depthModelMax.v4.cli run "$@"
    ;;
  setup)
    "$py" - <<'PY'
import importlib.util
from depthModelMax.v4 import preflight, registry

def main(argc: int, *argv: str) -> int:
    modules = ('torch', 'torchvision', 'numpy', 'cv2', 'huggingface_hub', 'moge')
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        print('Existing environment is missing required modules:', ', '.join(missing))
        return 1
    try:
        preflight.verify_installed_source('moge', registry.get('moge3_vitl').code_commit)
    except Exception as error:
        print(f'Existing MoGe source failed pinned-source verification: {error}')
        return 1
    print('Existing environment and pinned MoGe source verified; no packages were installed.')
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
PY
    ;;
  preflight|benchmark|prepare|audit|status|stop|export|report)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    [ "$cmd" = "prepare" ] && unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    exec "$py" -m depthModelMax.v4.cli "$cmd" "$@"
    ;;
  *) echo "train_v4.sh: unknown command '$cmd' (try --help)" >&2; exit 2 ;;
esac
