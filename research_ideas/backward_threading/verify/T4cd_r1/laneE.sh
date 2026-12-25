#!/bin/bash
# Review T4cd r1, lane E: complete the fully unstacked T4c protocol: finals at the picks of MY unstacked stage 2
# (rep SGD 0.01/20k, add Adam 0.003/20k, mlp Adam 0.003/5k; lin's pick SGD 0.03/5k is unchanged and already run).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python -W ignore::UserWarning"
run() { echo "== $(date +%T) $*"; $PY indep.py "$@"; echo "EXIT $* $?"; }
S=0,1,2,3,4,5,6,7,8,9
run c_final mlp adam 0.003 5000 $S
run c_final add adam 0.003 20000 $S
run c_final rep sgd 0.01 20000 $S
echo "LANE E DONE"
