#!/bin/bash
# T1 driver. Usage: t1_pipeline.sh <phase> [<phase> ...]   (phases run in order; stops at the first failure)
# Each phase runs 2 workers: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> <args> <w> 2 [extra]
# Logs: ../logs/t1_<phase>_w<w>.log, each ending with an explicit "exit_code=<n>" line.
set -u
cd "$(dirname "$0")"
PY=~/.venvs/orin/bin/python

run2() {  # run2 <phase-name> <extra-args-after-worker> <script and args before the worker index...>
  local name=$1 extra=$2; shift 2
  local w
  for w in 0 1; do
    ( OMP_NUM_THREADS=1 nice -n 15 $PY "$@" $w 2 $extra > ../logs/t1_${name}_w$w.log 2>&1
      echo "exit_code=$?" >> ../logs/t1_${name}_w$w.log ) &
  done
  wait
  for w in 0 1; do
    if ! tail -1 ../logs/t1_${name}_w$w.log | grep -q '^exit_code=0$'; then
      echo "PHASE $name FAILED (worker $w)"; return 1
    fi
  done
  echo "PHASE $name OK $(date +%H:%M:%S)"
}

for ph in "$@"; do
  case $ph in
    base_final) run2 base_final "" t1_base.py final || exit 1 ;;
    zs)         run2 zs "" t1_zs.py || exit 1 ;;
    s1_mlp64)   run2 s1_mlp64 "" t1_run.py s1 mlp64 all || exit 1 ;;
    s2_mlp64)   run2 s2_mlp64 "" t1_run.py s2 mlp64 all || exit 1 ;;
    final_mlp64) run2 final_mlp64 "" t1_run.py final mlp64 all || exit 1 ;;
    s1_mlp32)   run2 s1_mlp32 "" t1_run.py s1 mlp32 ft || exit 1 ;;
    s1_res64)   run2 s1_res64 "" t1_run.py s1 res64 ft || exit 1 ;;
    s2_mlp32)   run2 s2_mlp32 "" t1_run.py s2 mlp32 ft || exit 1 ;;
    s2_res64)   run2 s2_res64 "" t1_run.py s2 res64 ft || exit 1 ;;
    final_mlp32) run2 final_mlp32 "" t1_run.py final mlp32 ft || exit 1 ;;
    final_res64) run2 final_res64 "" t1_run.py final res64 ft || exit 1 ;;
    full_mlp64) run2 full_mlp64 "" t1_run.py full mlp64 ft || exit 1 ;;
    *) echo "unknown phase $ph"; exit 2 ;;
  esac
done
echo "PIPELINE DONE exit_code=0"
