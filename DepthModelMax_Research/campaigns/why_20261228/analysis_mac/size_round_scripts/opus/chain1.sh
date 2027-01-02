#!/bin/zsh
# one compute job at a time: waits for the extraction, then development photos under small changes, then training draws
cd <home>/VisualOdometry
source <code>/Globals/globalEnv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
O=DepthModelMax_Research/.scratch/size_20261229/opus
while pgrep -f "extract.py --sets arkit_dev,hypersim_dev,arkit,hypersim --cond clean" > /dev/null; do sleep 2; done
for z in z0.99 z0.96 flip; do
  python $O/extract.py --sets arkit_dev,hypersim_dev --cond $z --out dev_$z.npz > $O/dev_$z.log 2>&1
done
for c in aug keep; do
  python $O/extract.py --sets arkit,hypersim --cond $c --per-room 4 --out $c.npz > $O/$c.log 2>&1
done
