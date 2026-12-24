#!/bin/bash
# K23 jobs without any score. Run on ilab1 in code/ra.   sbatch --parsable -w ilab1 --mem=40G -t 01:30:00 -J x3_k23 gpu.sbatch bash x3_k23_run.sh <pilot|preds|c>
set -e
F=/freespace/local/$USER/x3/K23; O=$VO/results/x3/K23
ens() { for m in metricanything_pointmap foundationgeo unidepth_v2 unik3d; do python predict.py $m $1 $2 U; done; }
case $1 in
pilot) python x3_autopsy.py crops $F/pilot/panel 12; python x3_autopsy.py moge $F/pilot/panel; python x3_autopsy.py predict $F/pilot 24; ens $F/pilot/panel $F/pilot/ens ;;
preds) python x3_autopsy.py predict $O ;;
c)     python x3_autopsy.py crops $F/panel; python x3_autopsy.py moge $F/panel; mkdir -p $O/ens; cp $F/panel/index.jsonl $O/ens/index.jsonl; ens $F/panel $O/ens ;;
esac
