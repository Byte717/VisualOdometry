#!/bin/bash
# Review T4cd r2, lane J: own finals of rep at the Um and Uo picks (one process).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY impl2.py "$@"; echo "EXIT $* $?"; }
run final Um rep:adam:0.003:20000
run final Uo rep:sgd:0.01:20000
echo "LANE J DONE"
