# Shared settings for the DepthModelMax V2 scripts. Sourced, not executed.
# Every path can be overridden from the environment, e.g.
#   MAX_HOME=/nas/home/$USER/vo_max RUN=teacher_large scripts/launch_max.sh
set -euo pipefail
umask 077

MAX_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAX_HOME="${MAX_HOME:-$HOME/vo_max}"                 # persistent (NAS) root for everything below
MAX_VENV="${MAX_VENV:-$MAX_HOME/venv}"
MAX_DATA="${MAX_DATA:-$MAX_HOME/data}"
MAX_RUNS="${MAX_RUNS:-$MAX_HOME/runs}"
RUN="${RUN:-teacher_v2}"
RUN_DIR="${RUN_DIR:-$MAX_RUNS/$RUN}"
MAX_GPUS="${MAX_GPUS:-2}"
TMUX_SESSION="${TMUX_SESSION:-vomax-$RUN}"
export HF_HOME="${HF_HOME:-$MAX_HOME/hf_cache}"       # pretrained DINOv2 weights
export TORCH_HOME="${TORCH_HOME:-$MAX_HOME/torch_cache}"
export MAX_DATA PYTHONPATH="$MAX_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HF_HUB_DISABLE_TELEMETRY=1

die() { echo "error: $*" >&2; exit 1; }
info() { echo "[$(date '+%F %T')] $*"; }

private_dir() {  # create a directory readable only by you
  mkdir -p "$1"
  chmod 700 "$1"
}

activate_venv() {
  [[ -x "$MAX_VENV/bin/python" ]] || die "no environment at $MAX_VENV; run scripts/setup_max.sh first"
  # shellcheck disable=SC1091
  source "$MAX_VENV/bin/activate"
}

run_pids() {  # PIDs of this user's trainer processes for this run directory only
  pgrep -u "$(id -u)" -f -- "depthModelMax.v2.train.*--run-dir $RUN_DIR( |$)" || true
}
