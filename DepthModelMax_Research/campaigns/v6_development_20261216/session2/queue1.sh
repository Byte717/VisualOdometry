#!/bin/sh
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
S=DepthModelMax_Research/campaigns/v6_development_20261216/session2
L=$S/logs
for f in A.vitl foundationgeo; do for r in U K; do
  python $S/src/s2_lofo.py $f regime=$r units=family specs=C strategies=R0 seeds=3 tag=V6S2-07base > $L/q1_base_${f}_$r.log 2>&1
done; done
python $S/src/s2_lofo.py A.vitb regime=K units=family specs=C strategies=R0 seeds=3 tag=V6S2-07base > $L/q1_base_A.vitb_K.log 2>&1
python $S/src/s2_lofo.py A.vitb regime=U units=family specs=C strategies=R0 seeds=3 tag=V6S2-07base > $L/q1_base_A.vitb_U.log 2>&1
for f in A.vitb A.vitl foundationgeo; do
  python $S/src/s2_itr09.py $f regime=U spec=C base=R0 seeds=3 tag=V6S2-ITR09 > $L/q1_itr09_${f}_U.log 2>&1
done
for f in A.vitl foundationgeo A.vitb; do for r in U K; do
  python $S/src/s2_lofo.py $f regime=$r units=family specs=ITR_V1,ITR_V2,D,F strategies=R0 seeds=3 tag=V6S2-ITR03 > $L/q1_itr03_${f}_$r.log 2>&1
done; done
for f in A.vitb A.vitl foundationgeo; do
  python $S/src/s2_lofo.py $f regime=U units=family specs=C strategies=R0+offD,R0+offF,R0+offC seeds=3 tag=V6S2-ITR02 > $L/q1_itr02_${f}_U.log 2>&1
done
touch $S/queue1.done
