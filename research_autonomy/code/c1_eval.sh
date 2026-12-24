#!/bin/bash
# usage: c1_eval.sh <run name>   gate and stop sites, seven benchmark sets, three secondary sets. Used once, for the chosen configuration.
# panel: photos prepared like the training views (deciding, Amendment 5). panel_orig: original photos (reported only).
T=/freespace/local/$USER/train/c1; D=$T/ark,$T/av2,$T/ca,$T/hs,$T/pi,$T/ta,$T/ms1,$T/ms2; N=$1; O=$VO/results/r4/c1/$N; mkdir -p $O/panel $O/panel_orig
[ -f $T/runs/$N/best.json ] || { echo 'run not finished'; exit 1; }; cp $T/runs/$N/{best,config}.json $O/ || exit 1
python train_c1.py gate $T/runs/$N $D $O/gate.jsonl || exit 1
for P in c1_panel.py:panel train_c1.py:panel_orig; do C=${P%:*}; Q=${P#*:}
for s in NYUv2 KITTI ETH3D iBims-1 DDAD DIODE HAMMER; do python $C panel $T/runs/$N $VO/data/mb/$s $VO/results/mb/$s/moge2.jsonl $O/$Q/$s.jsonl || exit 1; done
for s in zedd:ZEDD rellis:RELLIS-3D fiord:FIORD; do python $C panel $T/runs/$N $VO/data/g1/${s%:*} $VO/results/g1/${s%:*}/moge2.jsonl $O/$Q/${s#*:}.jsonl || exit 1; done
done
