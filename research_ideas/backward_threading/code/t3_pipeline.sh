#!/bin/bash
# T3 job chains after stage 1 (run from code/). Two chains, one python process each (<= 2 at a time).
#   bash t3_pipeline.sh A   -> pointer width 64 K=3 then K=2 (stage 2 + final), then width 128 (picks of width 64)
#   bash t3_pipeline.sh B   -> pointer width 64 K=4 (stage 2 + final), extrapolation, CNN (smoke first)
# Every step writes logs/t3_<name>.log ending with "EXIT CODE <n>".
PY=~/.venvs/orin/bin/python
run() {  # run <logname> <args...>
  local name=$1; shift
  OMP_NUM_THREADS=1 nice -n 15 $PY "$@" > ../logs/t3_$name.log 2>&1
  local rc=$?
  echo "EXIT CODE $rc" >> ../logs/t3_$name.log
  echo "$(date +%H:%M:%S) $name exit $rc" >> ../logs/t3_pipeline_$CHAIN.log
  return $rc
}
CHAIN=$1
if [ "$CHAIN" = "A" ]; then
  run s2_w64_K3 t3_pointer.py stage2 --width 64 --Ks 3 --s1steps 5000 && \
  run final_w64_K3 t3_pointer.py final --width 64 --Ks 3 --s1steps 5000
  run s2_w64_K2 t3_pointer.py stage2 --width 64 --Ks 2 --s1steps 5000 && \
  run final_w64_K2 t3_pointer.py final --width 64 --Ks 2 --s1steps 5000
  run s2_w128 t3_pointer.py stage2 --width 128 --Ks 3,4,2 --s1steps 5000 --pick-width 64 && \
  run final_w128 t3_pointer.py final --width 128 --Ks 3,4,2 --s1steps 5000 --pick-width 64
elif [ "$CHAIN" = "B" ]; then
  run s2_w64_K4 t3_pointer.py stage2 --width 64 --Ks 4 --s1steps 5000 && \
  run final_w64_K4 t3_pointer.py final --width 64 --Ks 4 --s1steps 5000
  run extrap t3_extrap.py all
  run smoke_cnn_full t3_cnn.py all --smoke --rec t3_smoke_cnn && \
  run cnn t3_cnn.py all
fi
echo "$(date +%H:%M:%S) chain $CHAIN finished" >> ../logs/t3_pipeline_$CHAIN.log
