#!/bin/bash
# Review T4cd r1, lane D: extra checks, then the independent unstacked T4d runs (one process at a time).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python -W ignore::UserWarning"
run() { echo "== $(date +%T) $*"; $PY "$@"; echo "EXIT $* $?"; }
S=0,1,2,3,4,5,6,7,8,9
run extra_checks.py plain6
run extra_checks.py kswap
run indep.py d_final mlp_23_T6 adam 0.003 20000 $S
run indep.py d_final plain_d7 adam 0.003 20000 $S
run indep.py d_final plain_d5 adam 0.003 20000 $S
run indep.py d_final lin_23_T6 adam 0.003 20000 0,1
run indep.py d_final add_23_T6 adam 0.003 20000 0,1
run indep.py d_final rep_23_T6 adam 0.003 20000 0,1
run indep.py d_final plain_d25 sgd 0.01 20000 0,1
run indep.py d_s2 mlp_23_T6,lin_23_T6
echo "LANE D DONE"
