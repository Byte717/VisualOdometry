#!/bin/bash
# usage: x1_k3_run.sh <pilot|full>   GPU part of K3 and K4: features, heads, K4's lookups. `views` and `cells` come first (CPU). Reads no truth of the dev half and does not score.
# The pilot folder has no dev photos. Finished steps are skipped, so a stopped run can be started again.
W=/freespace/local/$USER/x1/K3/$1; O=$VO/results/x1/K3/$1; mkdir -p $O; set -e
[ -f $W/moge.npz ] || python x1_trunk.py moge $W
for t in dinov2 dinov2_378 dinov2_224 siglip2 vjepa2; do [ -f $W/${t}_views.npy ] || python x1_trunk.py feats $t $W; done
for t in dinov2 dinov2_378 dinov2_224 siglip2 vjepa2 moge2; do [ -f $W/${t}_pred.npz ] || python x1_trunk.py fit $t $W; done
if [ $1 = full ]; then for t in dinov2 siglip2; do [ -f $W/${t}_look.npz ] || python x1_trunk.py lookup $t $W; done; else python x1_trunk.py check $W $O; fi
cp $W/*_fit.json $W/*_pred.npz $O/; [ $1 != full ] || cp $W/*_look.npz $O/; echo finished $1
