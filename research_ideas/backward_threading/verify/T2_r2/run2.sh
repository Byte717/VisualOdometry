#!/bin/bash
# Runs one rerun set as 2 shards in parallel (at most 2 python processes); each log ends with EXIT=<code>.
cd "$(dirname "$0")" || exit 1
PY=~/.venvs/orin/bin/python
export OMP_NUM_THREADS=1
set_name=$1
for k in 0 1; do
  ( nice -n 15 $PY rerun.py "$set_name" $k/2 > rerun_${set_name}_s$k.log 2>&1; echo "EXIT=$?" >> rerun_${set_name}_s$k.log ) &
done
wait
echo "RUN2_DONE $set_name"
