#!/bin/bash
# Review T4cd r2, lane F: Uo finals at Uo's lin and add picks (one process).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY impl2.py "$@"; echo "EXIT $* $?"; }
run final Uo lin:sgd:0.03:5000
run final Uo add:sgd:0.03:20000
echo "LANE F DONE"
