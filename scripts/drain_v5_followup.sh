#!/usr/bin/env bash
set -euo pipefail

out=$(realpath -- "$1")
deployment=$(realpath -- "$2")
supervisor=$3
test "$supervisor" = "$(jq -r .pid "$out/supervisor.json")"
test "$(stat -c %U "/proc/$supervisor")" = "$USER"
test "$(readlink "/proc/$supervisor/cwd")" = "$deployment"
tr '\0' '\n' <"/proc/$supervisor/cmdline" | grep -Fx -- "$out"
tr '\0' '\n' <"/proc/$supervisor/cmdline" | grep -Fx -- '--adapt-from'
[[ $(ps -p "$supervisor" -o stat=) == T* ]]

parent=$(ps -p "$supervisor" -o ppid= | tr -d ' ')
if [[ $parent -le 1 ]] || ! tr '\0' '\n' <"/proc/$parent/cmdline" | grep -Fxq -- "$out"; then
    echo 'Unexpected launcher process' >&2
    exit 1
fi

queue="$out/closeout/drained_workers.tsv"
ps --ppid "$supervisor" -o pid=,args= | awk '/--worker adapt/ {print $1 "\t" $(NF-2)}' >"$queue"
while ps --ppid "$supervisor" -o stat= | awk '$1 !~ /^Z/ {active=1} END {exit !active}'; do
    sleep 3
done

while IFS=$'\t' read -r worker candidate; do
    if [[ ! -s $out/sustained/$candidate/result.json ]]; then
        echo "Worker $worker exited without a result receipt for $candidate. Existing checkpoint files were left intact." >&2
    fi
done <"$queue"

drained=$(date +%s)
jq -n --argjson supervisor "$supervisor" --argjson drained "$drained" --rawfile workers "$queue" \
    '{drained_at:$drained,original_supervisor:$supervisor,workers:($workers|split("\n")|map(select(length>0)|split("\t")|{pid:(.[0]|tonumber),candidate:.[1]}))}' \
    >"$out/closeout/training_stop.tmp"
mv -- "$out/closeout/training_stop.tmp" "$out/training_stop.json"
kill -TERM "$parent"
kill -TERM "$supervisor"
kill -CONT "$supervisor" 2>/dev/null || true
flock "$out/controller.lock" true
echo "Training drained at $(date -Is). Entering evaluation-only closeout."

cd "$deployment"
export PYTHONPATH="$deployment${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${MAX_VENV:-${MAX_HOME:-$HOME/vo_max}/venv-cu128}/bin/python" "$out/closeout/finalize_v5_followup.py" "$out"
