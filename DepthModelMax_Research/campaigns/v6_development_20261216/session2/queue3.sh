#!/bin/sh
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
S=DepthModelMax_Research/campaigns/v6_development_20261216/session2
L=$S/logs
while [ ! -f $S/queue2.done ]; do sleep 20; done
python $S/src/itr04_analysis.py A.vitb mode=diag > $L/q3_itr04_diag_vitb.log 2>&1
python $S/src/itr04_analysis.py A.vitb mode=train lams=0.3,1.0 seeds=3 > $L/q3_itr04_train_vitb.log 2>&1
python $S/src/s2_08_ensemble.py regime=U seeds=3 > $L/q3_ensemble.log 2>&1
python $S/src/s2_06_scaling.py A.vitb draws=3 seeds=2 > $L/q3_scaling.log 2>&1
python $S/src/s2_lofo.py A.vitb regime=U units=dataset specs=C strategies=R0,R0+offD seeds=3 tag=V6S2-07 > $L/q3_lodo_b.log 2>&1
python $S/src/s2_itr09.py A.vitb regime=U spec=C base=R0 units=dataset seeds=3 tag=V6S2-ITR09 > $L/q3_itr09_lodo_b.log 2>&1
touch $S/queue3.done
