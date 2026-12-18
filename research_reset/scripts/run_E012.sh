#!/bin/zsh
# E012: frozen-encoder screen on the 191 non-locked images, one fresh process per (arm, seed, fold) so that the
# MPS allocator/graph caches cannot accumulate across runs (E010 hit an MPS OOM after 36 runs in one process).
# Resumable: screen.py skips (arm, seed, fold) triples already present in the per-image JSONL.
cd /Users/Shared/Code/Projects/VisualOdometry || exit 1
source /Users/Shared/Code/Globals/globalEnv/bin/activate
EXP=E012_screen_vitb
COMMON="exp=$EXP steps=80 accum=4 model=moge2_vitb"
run() {  # scheme arm seed nfolds
  for f in $(seq 0 $(($4 - 1))); do
    python -B -W ignore research_reset/experiments/screen.py ${=COMMON} scheme=$1 arms=$2 seeds=$3 folds=$f \
      || echo "FAILED scheme=$1 arm=$2 seed=$3 fold=$f"
  done
}
echo "start $(date)"
run scene5 B0 0 5
run scene5 B1 0 5
run scene5 C4 0 5
run scene5 B1L 0 5
run scene5 B2 0 5
run scene5 C1 0 5
run scene5 B1 1 5
run scene5 C4 1 5
run scene5 B1 2 5
run scene5 C4 2 5
run lodo B1 0 5
run lodo C4 0 5
echo "done $(date)"
