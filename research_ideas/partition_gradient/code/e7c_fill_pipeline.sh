#!/bin/bash
# E7c repair after review round 1: e7c_fill.py phases tune -> final -> fresh -> ext, 2 shards each.
# Each phase starts only if both shards of the previous phase ended with "EXIT 0". At most 2 python processes.
cd "$(dirname "$0")" || exit 1
PY="$HOME/.venvs/orin/bin/python"
LOG=../logs

phase() {  # phase <mode>
  for k in 0 1; do
    (OMP_NUM_THREADS=1 nice -n 15 "$PY" e7c_fill.py "$1" $k 2 > $LOG/e7c_fill_$1_s$k.log 2>&1; echo "EXIT $?" >> $LOG/e7c_fill_$1_s$k.log) &
  done
  wait
  for k in 0 1; do
    if ! grep -q '^EXIT 0$' $LOG/e7c_fill_$1_s$k.log; then echo "phase $1 failed (shard $k) $(date)"; exit 2; fi
  done
  echo "phase $1 ok $(date)"
}

phase tune
phase final
phase fresh
phase ext
echo "pipeline done $(date)"
