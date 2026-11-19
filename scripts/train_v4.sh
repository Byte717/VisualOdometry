#!/usr/bin/env bash
# DepthModelMax V4 (GPSD, autonomous metric-depth campaign): the one launcher.
#
#   ./scripts/train_v4.sh setup           install the official model packages next to torch (pinned commits; explicit, optional)
#   ./scripts/train_v4.sh audit           dataset caches + split manifest + leakage proof
#   ./scripts/train_v4.sh prepare [...]   bounded dataset / checkpoint downloads (--models all, --dry-run)
#   ./scripts/train_v4.sh benchmark       pretrained baselines on development validation
#   ./scripts/train_v4.sh preflight       cheap GPU checks that must pass before a campaign
#   ./scripts/train_v4.sh run [...]       start or resume the campaign (detached; survives SSH disconnects)
#   ./scripts/train_v4.sh status | stop | export | report
#
# Safe under tmux and over SSH: `run` starts a detached supervisor (own session); a second `run` never starts a second
# campaign (the supervisor holds an exclusive lock). Environment: $MAX_VENV (default ~/vo_max/venv-cu128), $MAX_HOME
# (default ~/vo_max). Nothing is downloaded except by `prepare` and `setup`, both explicit.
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
if [ -z "$cmd" ] || [ "$cmd" = "-h" ] || [ "$cmd" = "--help" ]; then exec "$py" -m depthModelMax.v4.cli --help; fi
shift
case "$cmd" in
  setup)
    # Official packages at the commits recorded in depthModelMax/v4/registry.py, installed WITHOUT touching torch.
    constraints="$MAX_HOME/torch-constraints-venv-cu128.txt"
    cargs=(); [ -f "$constraints" ] && cargs=(-c "$constraints")
    "$py" -m pip install "${cargs[@]}" "git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a"
    "$py" -m pip install "${cargs[@]}" --no-deps "git+https://github.com/ByteDance-Seed/depth-anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4" || echo "setup: depth-anything-3 failed (candidate will be excluded)"
    "$py" -m pip install "${cargs[@]}" --no-deps "git+https://github.com/lpiccinelli-eth/UniDepth.git@8d8cfe4c7ee15297099983607febf0d4f32eb3d6" || echo "setup: UniDepth failed (candidate will be excluded)"
    mkdir -p "$MAX_HOME/third_party"
    if [ ! -d "$MAX_HOME/third_party/Metric3D" ]; then
      git clone https://github.com/YvanYin/Metric3D "$MAX_HOME/third_party/Metric3D" && git -C "$MAX_HOME/third_party/Metric3D" checkout eb5b6fac0dc155e4e52f576e304fbf11655ff339 || echo "setup: Metric3D clone failed (candidate will be excluded)"
      "$py" -m pip install "${cargs[@]}" mmengine || echo "setup: mmengine failed (Metric3D will be excluded)"
    fi
    echo "setup done. Verify with: ./scripts/train_v4.sh preflight"
    ;;
  run|preflight|benchmark|prepare|audit|status|stop|export|report)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    [ "$cmd" = "prepare" ] && unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    exec "$py" -m depthModelMax.v4.cli "$cmd" "$@"
    ;;
  *) echo "train_v4.sh: unknown command '$cmd' (try --help)" >&2; exit 2 ;;
esac
