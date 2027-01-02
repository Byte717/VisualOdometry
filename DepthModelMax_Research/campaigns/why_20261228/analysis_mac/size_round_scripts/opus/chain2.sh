#!/bin/zsh
cd <home>/VisualOdometry
source <code>/Globals/globalEnv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
O=DepthModelMax_Research/.scratch/size_20261229/opus
while pgrep -f "chain1.sh" > /dev/null; do sleep 2; done
for c in aug keep; do
  python $O/extract.py --sets arkit,hypersim --cond $c --per-room 4 --out $c.npz > $O/$c.log 2>&1
done
python $O/extract.py --sets nyu --cond clean --out nyu_clean.npz > $O/nyu_clean.log 2>&1
python $O/extract.py --sets nyu --cond z0.99 --out nyu_z0.99.npz > $O/nyu_z0.99.log 2>&1
python $O/extract.py --sets ibims --cond clean --out ibims_clean.npz > $O/ibims_clean.log 2>&1
python $O/extract.py --sets ibims --cond z0.99 --out ibims_z0.99.npz > $O/ibims_z0.99.log 2>&1
python $O/copy_sweep.py --set dev --zooms 1.0 --out copy_dev.npz > $O/copy_dev.log 2>&1
python $O/copy_sweep.py --set train --zooms 1.0,0.99,0.9,1.25 --out copy_train.npz > $O/copy_train.log 2>&1
