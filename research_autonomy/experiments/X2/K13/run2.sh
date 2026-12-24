#!/bin/bash
# K13, scored signs: depth maps, then the one score. Stops at the first failure.
set -e -o pipefail
VO=/common/users/$USER/vo; W=/freespace/local/$USER/x2/K13; O=$VO/results/x2/K13; cd $VO/code/ra; . $VO/env/bin/activate; export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
[ "$(md5sum x2_sign.py | cut -c1-32)" = fa1e5fe9a3586ab778cd7eb7321af3c3 ]; [ ! -e $O/B.json ]; [ ! -e $W/main/maps.jsonl ]; [ "$(md5sum $W/main/masks.jsonl | cut -c1-32)" = d0d1fbdc8baab82b6b611d37ef47ecf4 ]
echo "== maps $(date +%H:%M:%S)"; python x2_sign.py maps $W $O main partA-not-run-D60 2>&1 | tee $O/main_maps.txt
md5sum $W/main/maps.jsonl | cut -c1-32 | tee $O/main_maps_md5.txt; [ "$(md5sum $W/main/masks.jsonl | cut -c1-32)" = d0d1fbdc8baab82b6b611d37ef47ecf4 ]
echo "== scoreB $(date +%H:%M:%S)"; python x2_sign.py scoreB $W $O main partA-not-run-D60 2>&1 | tee $O/main_scoreB.txt
echo "ALL DONE $(date +%H:%M:%S)"
