#!/bin/bash
# Review T4cd r1, lane A: bit-for-bit reruns of T4c with the builder's code (one process at a time).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY rerun_repro.py "$@"; echo "EXIT $* $?"; }
run c_check
run c_final rep,add,lin,mlp
run c_shared rep,add,lin
run c_s2 rep,add,lin,mlp
run c_neartie add:adam:0.003:20000,mlp:adam:0.003:20000,add:sgd:0.03:20000
echo "LANE A DONE"
