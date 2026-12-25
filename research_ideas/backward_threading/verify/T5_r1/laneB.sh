#!/bin/bash
# Reviewer lane B: independent unstacked reimplementation (indep.py), primary arms, seeds 0-4 then 5-9.
cd "$(dirname "$0")"
PY=~/.venvs/orin/bin/python
for seeds in 0,1,2,3,4 5,6,7,8,9; do
  for scheme in randT multiT; do
    for v in lin mlp add; do
      OMP_NUM_THREADS=1 nice -n 15 $PY indep.py $scheme $v $seeds
      echo "indep $scheme $v $seeds EXIT $?"
    done
  done
done
echo "LANE B DONE"
