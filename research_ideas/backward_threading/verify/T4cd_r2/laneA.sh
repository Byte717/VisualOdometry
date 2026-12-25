#!/bin/bash
# Review T4cd r2, lane A: T4c bit-for-bit reruns (builder code), then the new Ug implementation (one process).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY rerun.py "$@"; echo "EXIT $* $?"; }
run c_final rep,add,lin,mlp
run c_s2 add
run c_s2 mlp
run c_nt add:adam:0.003:20000
run c_nt mlp:adam:0.003:5000
for r in rep:adam:0.001:20000 rep:sgd:0.01:20000 add:sgd:0.01:20000 add:adam:0.003:20000 lin:sgd:0.03:5000 mlp:sgd:0.01:5000 mlp:adam:0.003:5000; do
  run c_uf $r:0+9
done
for r in add:adam:0.003 mlp:adam:0.003 lin:sgd:0.01 rep:sgd:0.01; do
  run c_us2 $r:100+101+102
done
run c_s1 rep:adam:0.003:100+101+102
run c_s1 rep:adam:0.001:100+101+102
run c_ug
echo "LANE A DONE"
