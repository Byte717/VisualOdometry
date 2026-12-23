#!/bin/bash
# usage: c1_run.sh <run name> key=value...     one Block C1 training run on all seven families (scores the 'stop' sites only). Scoring: c1_eval.sh
T=/freespace/local/$USER/train/c1; D=$T/ark,$T/av2,$T/ca,$T/hs,$T/pi,$T/ta,$T/ms1,$T/ms2; O=$VO/results/r4/c1
N=$1; shift; mkdir -p $O/$N; python train_c1.py fit $D $T/runs/$N ckpt=0 "$@" || exit 1
cp $T/runs/$N/{log.jsonl,config.json,best.json} $O/$N/
