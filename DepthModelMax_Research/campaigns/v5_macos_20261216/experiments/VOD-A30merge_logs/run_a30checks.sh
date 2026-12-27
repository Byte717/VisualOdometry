#!/bin/zsh
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
PY=/Users/Shared/Code/Globals/globalEnv/bin/python
M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments; OLD=$X/VOD-A26merge_logs; G=$X/VOD-A30merge_logs
ID=$(python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = 3f8dde86d7885a495715a9fe37cea3c4287b37b95be80ce782318918f1a1cb96 ] || { echo "identity $ID"; exit 8; }
$PY -m research_reset.vodepth.harness eval --manifest $M --plan $X/VOD-E018_wridge_plan --exp-id VOD-A30merge --name wridge_reread --no-controls --max-minutes 60 > $G/c1_wridge.log 2>&1; rc=$?; echo "C1 rc=$rc"; [ $rc = 0 ] || exit 11
python $OLD/rows_eq.py --json $G/c1_wridge.json $X/VOD-A30merge_wridge_reread/vitl-W2401+ridge_dev $X/VOD-E023_wridge_eval/vitl-W2401+ridge_dev | tail -1
$PY $OLD/heal_reread.py --exp $X/VOD-E022_b1_heal_tied_heads --update 0 --out $X/VOD-A30merge_b1u0_reread --controls off --device mps > $G/c2_b1u0.log 2>&1; rc=$?; echo "C2 rc=$rc"; [ $rc = 0 ] || exit 12
python $OLD/rows_eq.py --json $G/c2_b1u0.json $X/VOD-A30merge_b1u0_reread/VOD-E022_b1_heal_tied_heads@u0000_dev $X/VOD-E022_b1_heal_tied_heads/harness_reads/VOD-E022_b1_heal_tied_heads@u0000_dev | tail -1
