#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MAX_HOME="${MAX_HOME:-$HOME/vo_max}"
export MAX_VENV="${MAX_VENV:-$MAX_HOME/venv-cu128}"
out="${MAX_RUNS:-$MAX_HOME/runs}/_v5_recovery"
if [[ ${1:-} == monitor ]]; then
  shopt -s nullglob
  while true; do
    date -Is
    if [[ -f "$out/recovery.log" ]]; then
      grep -E '^(Started|Checking|Evaluating|Assembling|Recovery exited|[^ ]+: worker exited)' "$out/recovery.log" | tail -n 8 || true
    fi
    for log in "$out"/logs/*.log; do
      [[ -s "$log" ]] || continue
      grep -E '^(.* (development|historical|final) (common|native)/|[^ ]+ (common|native)/|.*Error:|Adapter retry finished)' "$log" | tail -n 1 || true
    done
    if [[ ${2:-} == --once ]]; then break; fi
    sleep 20
  done
  exit 0
fi
[[ $(uname -s) == Linux ]] || { echo 'Evaluation requires the Lambda host.' >&2; exit 2; }
[[ -x "$MAX_VENV/bin/python" ]] || { echo "Missing $MAX_VENV/bin/python" >&2; exit 2; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"
exec 9>"$out/launch.lock"
flock -n 9 || { echo "Recovery is already running. See $out/recovery.log"; exit 1; }
nohup setsid bash -c '
  echo "Started V5 recovery at $(date -Is)"
  "$MAX_VENV/bin/python" -m depthModelMax.v5.recovery "$@"
  rc=$?
  echo "Recovery exited $rc at $(date -Is)"
  exit "$rc"
' recovery "$@" >>"$out/recovery.log" 2>&1 </dev/null &
echo "Detached recovery. Follow $out/recovery.log or run $0 monitor."
