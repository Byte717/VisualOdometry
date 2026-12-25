#!/bin/bash
# Review T4cd r2, lane I: own finals of mlp at the Um and Uo picks (one process).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY impl2.py "$@"; echo "EXIT $* $?"; }
run final Um mlp:adam:0.003:20000
run final Uo mlp:adam:0.003:5000
echo "LANE I DONE"
