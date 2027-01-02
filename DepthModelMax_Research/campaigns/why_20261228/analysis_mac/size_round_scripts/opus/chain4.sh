#!/bin/zsh
cd <home>/VisualOdometry
source <code>/Globals/globalEnv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
O=DepthModelMax_Research/.scratch/size_20261229/opus
while pgrep -f "opus/chain3.sh" > /dev/null; do sleep 2; done
python $O/verify.py > $O/verify.log 2>&1
python $O/probes.py > $O/probes.log 2>&1
python $O/heads2.py > $O/heads2.log 2>&1
python $O/trunks.py > $O/trunks.log 2>&1
python $O/layers.py s0 s1 > $O/layers.log 2>&1
python $O/probe_layers.py s0 s1 > $O/probe_layers.log 2>&1
