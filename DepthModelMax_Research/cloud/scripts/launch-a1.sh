#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} != --start || $# -lt 3 || $(uname -s) != Linux ]]; then
    echo 'Usage on an allocated Linux CUDA server: launch-a1.sh --start RUN --from-state STATE --end-step N [OPTIONS]' >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
run=$(realpath -m -- "$2")
shift 2
venv=${MAX_VENV:-$root/cloud/.venv}
logdir="$run.launch"
test -x "$venv/bin/python"
mkdir -p "$logdir"
nohup setsid bash -c '
    set -euo pipefail
    root=$1; run=$2; venv=$3; logdir=$4
    shift 4
    exec 9>"$logdir/launcher.lock"
    flock -n 9 || { echo "A launcher already owns this run."; exit 1; }
    printf "%s\n" "$$" >"$logdir/pid"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    rc=0
    "$venv/bin/python" "$root/cloud/scripts/a1.py" train --run "$run" --execute "$@" || rc=$?
    printf "%s\n" "$rc" >"$logdir/exit_code"
    exit "$rc"
' launch-a1 "$root" "$run" "$venv" "$logdir" "$@" >>"$logdir/training.log" 2>&1 </dev/null &
printf 'Detached PID %s. Log %s\n' "$!" "$logdir/training.log"
