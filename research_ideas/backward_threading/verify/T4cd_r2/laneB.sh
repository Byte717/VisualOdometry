#!/bin/bash
# Review T4cd r2, lane B: T4d bit-for-bit reruns (builder code), then the new S3 implementation of T4c (one process).
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) $*"; $PY rerun.py "$@"; echo "EXIT $* $?"; }
run d_final mlp_23_T6,plain_d7,lin_23_T6
run d_plain6
for c in lin_23_T6 plain_d6 mlp_23_T6 plain_d7 plain_d5; do
  run d_uf $c:adam:0.003:20000:0+9
done
run d_us2 lin_23_T6:adam:0.003:100+101+102
run d_us2 mlp_23_T6:adam:0.001:100+101+102
run d_us2 mlp_23_T6:adam:0.003:100+101+102
run d_s1 mlp_23_T6:adam:0.003:100+101+102
run c_s3
echo "LANE B DONE"
