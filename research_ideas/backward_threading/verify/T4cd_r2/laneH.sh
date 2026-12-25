#!/bin/bash
# Review T4cd r2, lane H: complete implementation Uo (stage 2 of rep and mlp) (one process).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY impl2.py "$@"; echo "EXIT $* $?"; }
run s2 Uo rep,mlp
echo "LANE H DONE"
