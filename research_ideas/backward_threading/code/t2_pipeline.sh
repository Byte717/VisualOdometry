#!/bin/bash
# T2 pipeline: each phase runs as 2 shards in parallel (at most 2 python processes), then waits.
# Stops at the first phase whose exit status is not 0. Logs: ../logs/t2_<phase>_<tag>_s<k>.log,
# each ending with an "EXIT=<code>" line. Usage: bash t2_pipeline.sh <group>  (group: main | mlp32)
cd "$(dirname "$0")" || exit 1
PY=~/.venvs/orin/bin/python
export OMP_NUM_THREADS=1

run2() {  # run2 <tag> <phase> [args...]
  local tag=$1 phase=$2; shift 2
  local pids=() k
  for k in 0 1; do
    ( nice -n 15 $PY t2_run.py "$phase" "$@" --shard $k/2 > ../logs/t2_${phase}_${tag}_s$k.log 2>&1
      echo "EXIT=$?" >> ../logs/t2_${phase}_${tag}_s$k.log ) &
    pids+=($!)
  done
  wait "${pids[@]}"
  for k in 0 1; do
    if ! tail -1 ../logs/t2_${phase}_${tag}_s$k.log | grep -q '^EXIT=0$'; then
      echo "PHASE FAILED: $phase $tag shard $k"; return 1
    fi
  done
  echo "PHASE OK: $phase $tag $(date +%H:%M:%S)"
}

case "$1" in
  main)
    run2 mlp64 recipe --arch mlp64 || exit 1
    run2 mlp64 stage1 --arch mlp64 || exit 1
    run2 mlp64 stage2 --arch mlp64 || exit 1
    run2 mlp64 final --arch mlp64 || exit 1
    run2 mlp32 cap-recipe || exit 1
    run2 mlp32 cap-stage1 || exit 1
    run2 mlp32 cap-stage2 || exit 1
    run2 mlp32 cap-final || exit 1
    run2 mlp64 frontier || exit 1
    ;;
  fresh)  # SPEC: a primary comparison that WORKS on a standard task is rerun on fresh seeds 10-19
    run2 mlp64fresh final --arch mlp64 --final-phase fresh --seeds 10-19 --tasks planted,global,digits2 || exit 1
    ;;
  fresh32)  # SPEC: anything that WORKS on a standard task is checked on fresh seeds 10-19 (mlp32 is secondary)
    run2 mlp32fresh final --arch mlp32 --final-phase fresh --seeds 10-19 --tasks global,digits10 || exit 1
    ;;
  redo)  # after t2_supersede_v1.py: rerun the runs missing under the corrected tie rule (resume logic)
    run2 mlp64redo stage1 --arch mlp64 || exit 1
    run2 mlp64redo stage2 --arch mlp64 || exit 1
    run2 mlp64redo final --arch mlp64 || exit 1
    run2 mlp64redo frontier || exit 1
    run2 mlp32redo stage2 --arch mlp32 || exit 1
    run2 mlp32redo final --arch mlp32 || exit 1
    run2 mlp32redo cap-stage2 || exit 1
    run2 mlp32redo cap-final || exit 1
    ;;
  repair1)  # review round 1, after t2_supersede_r1.py (resume logic reruns only the missing runs)
    # B1: sc-plain-flop with the MAC-closest depth for the i = 1 picks (mlp64 planted, mlp32 digits10)
    run2 mlp64r1 stage2 --arch mlp64 || exit 1
    run2 mlp32r1 stage2 --arch mlp32 || exit 1
    run2 mlp64r1 final --arch mlp64 --tasks planted --arms plain-flop || exit 1
    run2 mlp32r1 final --arch mlp32 --tasks digits10 --arms plain-flop || exit 1
    run2 mlp64r1fresh final --arch mlp64 --final-phase fresh --seeds 10-19 --tasks planted --arms plain-flop || exit 1
    run2 mlp32r1fresh-d10 final --arch mlp32 --final-phase fresh --seeds 10-19 --tasks digits10 --arms plain-flop || exit 1
    # B2: mlp32 planted loop - plain-same WORKS on seeds 0-9 -> fresh seeds 10-19, all five arms
    run2 mlp32r1fresh-planted final --arch mlp32 --final-phase fresh --seeds 10-19 --tasks planted || exit 1
    ;;
  repair1x)  # exploratory (review E2 suggestion): plain-param + 1 layer on mlp64 planted, seeds 0-19
    run2 mlp64r1x xstage2 --arch mlp64 --tasks planted || exit 1
    run2 mlp64r1x xfinal --arch mlp64 --tasks planted --seeds 0-19 || exit 1
    ;;
  mlp32)
    run2 mlp32 recipe --arch mlp32 || exit 1
    run2 mlp32 stage1 --arch mlp32 || exit 1
    run2 mlp32 stage2 --arch mlp32 || exit 1
    run2 mlp32 final --arch mlp32 || exit 1
    ;;
  *) echo "usage: $0 main|fresh|fresh32|mlp32|redo|repair1|repair1x"; exit 2 ;;
esac
echo "PIPELINE DONE $1"
