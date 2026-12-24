#!/bin/bash
# usage: c2_run.sh <run name> seed=N     one Block C2 run: C1's winner (b) with half of the samples virtual views. train_c2.py = train_c1.py + c2_train.patch. Kept beside the C1 runs, so c1_eval.sh can score it.
T=/freespace/local/$USER/train/c1; D=$T/ark,$T/av2,$T/ca,$T/hs,$T/pi,$T/ta,$T/ms1,$T/ms2; V=${T%c1}c2v2; O=$VO/results/r4/c1
N=$1; shift; mkdir -p $O/$N; python train_c2.py fit $D $T/runs/$N ckpt=0 lr=4.5e-6 virt=.5 vdirs=$V/ark,$V/av2,$V/ca,$V/hs,$V/pi,$V/ta,$V/ms1 "$@" || exit 1
cp $T/runs/$N/{log.jsonl,config.json,best.json} $O/$N/
