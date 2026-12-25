#!/bin/bash
# Review T4cd r2, lane C: implementation Um (masked unstacked), T4c stage 2 of lin and add (one process).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY impl2.py "$@"; echo "EXIT $* $?"; }
run s2 Um lin,add
echo "LANE C DONE"
