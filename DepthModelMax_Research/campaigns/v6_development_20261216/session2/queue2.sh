#!/bin/sh
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
S=DepthModelMax_Research/campaigns/v6_development_20261216/session2
L=$S/logs
python $S/src/itr05_extract.py A.vitl cap=80 > $L/q2_itr05_vitl.log 2>&1
python $S/src/itr05_extract.py foundationgeo cap=80 > $L/q2_itr05_fg.log 2>&1
python $S/src/itr05_eval.py > $L/q2_itr05_eval.log 2>&1
python $S/src/itr04_extract.py A.vitb buckets=dev,train frac=0.7 > $L/q2_itr04_vitb.log 2>&1
python $S/src/itr04_extract.py A.vitl buckets=dev frac=0.7 > $L/q2_itr04_vitl.log 2>&1
python $S/src/s2_itr09.py A.vitb regime=U spec=C base=R0+offF seeds=3 tag=V6S2-ITR02cal > $L/q2_itr02cal.log 2>&1
touch $S/queue2.done
