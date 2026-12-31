#!/bin/bash
export VO=/common/users/$USER/vo NG=/freespace/local/$USER/ng NG_DEV_MANIFEST=/common/users/$USER/vo/ng_dev/manifest.json
export NG_THIRD_PARTY=$VO/code/third_party OMP_NUM_THREADS=2
cd $VO/code/ra_y2/nextgen && . $VO/env/bin/activate && nice -n 15 python p2_offset.py --config=configs/p2b_vitl_to_vitb.json --out=$VO/results/x38_p2/k_offset.json
echo $? > $VO/results/x38_p2/k_offset.exit
