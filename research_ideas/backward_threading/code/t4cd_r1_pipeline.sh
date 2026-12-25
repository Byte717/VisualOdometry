#!/bin/bash
# T4cd repair round 1: two lanes, one python process each (at most 2 of this group at a time).
# Usage (from code/): bash t4cd_r1_pipeline.sh A   (T4c)   |   bash t4cd_r1_pipeline.sh B   (K check, T4d)
cd "$(dirname "$0")"
PY="nice -n 15 env OMP_NUM_THREADS=1 $HOME/.venvs/orin/bin/python"
run() { echo "== $(date +%T) t4cd_r1.py $*"; $PY t4cd_r1.py "$@"; echo "EXIT t4cd_r1.py $* $?"; }
if [ "$1" = "A" ]; then
  run c_s2u
  run c_finu
  run c_s2s1
  run c_fins
elif [ "$1" = "B" ]; then
  run kswap
  run d_plain6
  run d_s2u
  run d_finu
  run d_s2s1
  run d_fins
else
  echo "lane A or B"; exit 2
fi
echo "LANE $1 DONE"
