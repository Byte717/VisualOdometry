#!/bin/bash
# usage: g1_predict.sh <panel> <results>   every Gate 1 prediction for one fresh family (resumable). Does not score: arms.py gate1 runs once, after all panels are frozen.
set -e
P=$1; R=$2; O="--maps --mapsize=1024"; ENS="metricanything_pointmap foundationgeo unidepth_v2 unik3d"
mkdir -p $R/consensus $R/unik3dfocal
for m in $ENS moge2; do python predict.py $m $P $R U,K $O; done
python arms.py focals $P $R
for m in $ENS; do python predict.py $m $P $R/consensus S $O --focal=$R/consensus_focal.json; done
python predict.py metricanything_pointmap $P $R/unik3dfocal S $O --focal=$R/unik3d_focal.json
