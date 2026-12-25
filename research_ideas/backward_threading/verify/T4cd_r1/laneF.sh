#!/bin/bash
# Review T4cd r1, lane F: complete the fully unstacked T4d protocol: stage 2 of add and rep loops, then (best loop lin
# under my unstacked stage 2) plain_d6 stage 2 and finals, and the lin finals for seeds 2-9.
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python -W ignore::UserWarning"
run() { echo "== $(date +%T) $*"; $PY indep.py "$@"; echo "EXIT $* $?"; }
run d_s2 add_23_T6,rep_23_T6
run d_s2 plain_d6
run d_final lin_23_T6 adam 0.003 20000 2,3,4,5,6,7,8,9
echo "LANE F DONE"
