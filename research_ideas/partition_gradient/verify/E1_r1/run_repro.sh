#!/bin/zsh
# Reviewer reproduction of E1 final runs on seeds 2 and 7 (cells given as args: task:regime ...)
cd /Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_ideas/partition_gradient/code
for cell in "$@"; do
  t=${cell%%:*}; r=${cell##*:}
  OMP_NUM_THREADS=1 PYTHONPATH=$PWD nice -n 15 /Users/<owner>/.venvs/orin/bin/python -W ignore ../verify/E1_r1/e1_run.py final $t $r
  echo "EXIT final $t $r status $?"
done
