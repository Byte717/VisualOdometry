#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
export MAX_VENV="${MAX_VENV:-$MAX_HOME/venv-cu128}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo 'Usage: scripts/train_v5_followup.sh RUN_DIRECTORY [--hours 60] [--gpus 0,1] [--finish-by ISO8601]'
  echo '       scripts/train_v5_followup.sh monitor RUN_DIRECTORY [--once]'
  exit 0
fi
if [[ ${1:-} == monitor ]]; then
  [[ $# -ge 2 ]] || { echo 'Supply the separate run directory.' >&2; exit 2; }
  shopt -s nullglob
  while true; do
    date -Is
    if [[ -f "$2/status.json" ]]; then cat "$2/status.json"; echo; fi
    if [[ -f "$2/campaign.log" ]]; then tail -n 6 "$2/campaign.log"; fi
    for log in "$2"/logs/*.log; do
      [[ -s "$log" ]] || continue
      printf '%s  ' "${log##*/}"
      tail -n 1 "$log"
    done
    if [[ ${3:-} == --once ]]; then break; fi
    sleep 20
  done
  exit 0
fi
[[ $(uname -s) == Linux && $# -ge 1 ]] || { echo 'Supply a separate run directory on Lambda.' >&2; exit 2; }
[[ -x "$MAX_VENV/bin/python" ]] || { echo "Missing $MAX_VENV/bin/python" >&2; exit 2; }
out="$(realpath -m -- "$1")"
shift
runs="$(realpath -m -- "${MAX_RUNS:-$MAX_HOME/runs}")"
if [[ "$out" == "$runs" || "$runs" == "$out/"* || "$out" == / ]]; then
  echo 'Use a separate follow-up run directory.' >&2
  exit 2
fi
case "$out" in
  "$runs/_v4"|"$runs/_v4/"*|"$runs/_v5"|"$runs/_v5/"*|"$runs/_v5_recovery"|"$runs/_v5_recovery/"*)
    echo 'Use a separate follow-up run directory.' >&2
    exit 2
    ;;
esac
mkdir -p "$out"
exec 9>"$out/launch.lock"
flock -n 9 || { echo "Follow-up already running. See $out/campaign.log"; exit 1; }
nohup setsid bash -c '
  out=$1
  shift
  echo "Started V5 follow-up at $(date -Is)"
  for attempt in 1 2 3; do
    "$MAX_VENV/bin/python" -m depthModelMax.v5.followup --output "$out" "$@"
    rc=$?
    if [[ $rc == 0 ]] || grep -q finished "$out/status.json" 2>/dev/null; then break; fi
    if [[ $attempt != 3 ]]; then
      echo "Supervisor exited $rc. Retrying in 30 seconds from persisted state."
      sleep 30
    fi
  done
  echo "V5 follow-up exited $rc at $(date -Is)"
  exit "$rc"
' followup "$out" "$@" >>"$out/campaign.log" 2>&1 </dev/null &
echo "Detached V5 follow-up PID $!. Log $out/campaign.log"
