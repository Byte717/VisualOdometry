#!/bin/bash
# Review T4cd r1, lane C: independent unstacked reimplementation of T4c (one process at a time).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python -W ignore::UserWarning"
run() { echo "== $(date +%T) $*"; $PY indep.py "$@"; echo "EXIT $* $?"; }
S=0,1,2,3,4,5,6,7,8,9
run c_final rep adam 0.001 20000 $S
run c_final add sgd 0.01 20000 $S
run c_final lin sgd 0.03 5000 $S
run c_final mlp sgd 0.01 5000 $S
run c_s2 rep,add,lin,mlp
echo "LANE C DONE"
