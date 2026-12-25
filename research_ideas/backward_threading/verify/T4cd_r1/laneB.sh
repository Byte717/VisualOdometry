#!/bin/bash
# Review T4cd r1, lane B: bit-for-bit reruns of T4d with the builder's code (one process at a time).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY rerun_repro.py "$@"; echo "EXIT $* $?"; }
run d_final mlp_23_T6,plain_d7,plain_d5,lin_23_T6,add_23_T6,rep_23_T6,plain_d25
run d_s2 mlp_23_T6,lin_23_T6,plain_d7
run d_fresh mlp_23_T6,plain_d7
echo "LANE B DONE"
