#!/bin/bash
# T3 repair round 1: job chains after the 20,000-step stage 1 (t3_r1_stage1.py) has finished. Run from code/.
# Two chains, one python process each (<= 2 at a time):
#   bash t3_r1_pipeline.sh A   -> K = 3 (stage 2, seeds 0-9, seeds 10-19), then K = 2 (stage 2, seeds 0-9)
#   bash t3_r1_pipeline.sh B   -> K = 4 (stage 2, seeds 0-9, seeds 10-19), then B2: MAC-closest plain-flop for
#                                 the first run's pick (K = 3, 4, 2)
# Every step writes logs/t3_r1_<name>.log ending with "EXIT CODE <n>"; a failed step stops its chain.
PY=~/.venvs/orin/bin/python
run() {  # run <logname> <args...>
  local name=$1; shift
  OMP_NUM_THREADS=1 nice -n 15 $PY "$@" > ../logs/t3_r1_$name.log 2>&1
  local rc=$?
  echo "EXIT CODE $rc" >> ../logs/t3_r1_$name.log
  echo "$(date +%H:%M:%S) $name exit $rc" >> ../logs/t3_r1_pipeline_$CHAIN.log
  return $rc
}
CHAIN=$1
if [ "$CHAIN" = "A" ]; then
  run s2_K3 t3_r1.py stage2 --Ks 3 && run final_K3 t3_r1.py final --Ks 3 && run fresh_K3 t3_r1.py fresh --Ks 3 && \
  run s2_K2 t3_r1.py stage2 --Ks 2 && run final_K2 t3_r1.py final --Ks 2
elif [ "$CHAIN" = "B" ]; then
  run s2_K4 t3_r1.py stage2 --Ks 4 && run final_K4 t3_r1.py final --Ks 4 && run fresh_K4 t3_r1.py fresh --Ks 4 && \
  run d8 t3_r1.py d8 --Ks 3,4,2
fi
echo "$(date +%H:%M:%S) chain $CHAIN finished" >> ../logs/t3_r1_pipeline_$CHAIN.log
