#!/bin/bash
# Review T4cd r2, lane E: Um finals at Um's lin and add picks (one process).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY impl2.py "$@"; echo "EXIT $* $?"; }
run final Um lin:sgd:0.03:5000
run final Um add:sgd:0.01:20000
echo "LANE E DONE"
