#!/bin/bash
# E7c phases after the primary tuning (which was started by hand with the same command pattern):
#   final primary (2 shards) -> tune expl (2 shards) -> final expl (2 shards) -> reference rerun.
# Each phase starts only if every shard of the previous phase ended with "EXIT 0". At most 2 python processes.
cd "$(dirname "$0")" || exit 1
PY="$HOME/.venvs/orin/bin/python"
LOG=../logs

wait_ok() {  # wait_ok <log> ...: wait for EXIT lines, fail unless all are EXIT 0
  for f in "$@"; do
    until grep -q '^EXIT ' "$f" 2>/dev/null; do sleep 30; done
    if ! grep -q '^EXIT 0$' "$f"; then echo "phase failed: $f"; exit 2; fi
  done
}

phase() {  # phase <mode> <set>
  for k in 0 1; do
    (OMP_NUM_THREADS=1 nice -n 15 "$PY" e7c_run.py "$1" "$2" $k 2 > $LOG/e7c_$1_$2_s$k.log 2>&1; echo "EXIT $?" >> $LOG/e7c_$1_$2_s$k.log) &
  done
  wait
  wait_ok $LOG/e7c_$1_$2_s0.log $LOG/e7c_$1_$2_s1.log
  echo "phase $1 $2 ok $(date)"
}

wait_ok $LOG/e7c_tune_primary_s0.log $LOG/e7c_tune_primary_s1.log
echo "tune primary ok $(date)"
phase final primary
phase tune expl
phase final expl
# reference rerun with the final e7c_run.py (same function, new record file; the analysis compares the two)
(OMP_NUM_THREADS=1 nice -n 15 "$PY" -W ignore -c "import common as C, e7c_run as E; C.setup(1); E.run_ref(C.Recorder('e7c_ref_rerun', E.CODE_PATHS))" > $LOG/e7c_ref_rerun.log 2>&1; echo "EXIT $?" >> $LOG/e7c_ref_rerun.log)
wait_ok $LOG/e7c_ref_rerun.log
echo "pipeline done $(date)"
