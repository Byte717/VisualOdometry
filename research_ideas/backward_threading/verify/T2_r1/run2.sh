#!/bin/bash
# Reviewer launcher: run2.sh <set> [extra args]  -> 2 shards of rerun.py in parallel, logs rerun_<set>_s<k>.log
# each ending with EXIT=<code>; prints ALL_EXIT=<0|1> at the end.
cd "$(dirname "$0")" || exit 1
PY=~/.venvs/orin/bin/python
export OMP_NUM_THREADS=1
set_=$1; shift
pids=()
for k in 0 1; do
  ( nice -n 15 $PY rerun.py "$set_" --shard $k/2 "$@" > rerun_${set_}_s$k.log 2>&1
    echo "EXIT=$?" >> rerun_${set_}_s$k.log ) &
  pids+=($!)
done
wait "${pids[@]}"
st=0
for k in 0 1; do tail -1 rerun_${set_}_s$k.log | grep -q '^EXIT=0$' || st=1; done
echo "ALL_EXIT=$st"
