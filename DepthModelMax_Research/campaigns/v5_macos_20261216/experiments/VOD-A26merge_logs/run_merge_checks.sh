#!/bin/zsh
# A26/A27 merge checks C1 and C2 (Amendment 26 section 5; Amendment 28 section 3), MPS, one at a time.
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments
M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl
G=$X/VOD-A26merge_logs
ID=$(python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f ] || { echo "identity changed: $ID"; exit 8; }
echo "C1 start $(date +%T)"
python -m research_reset.vodepth.harness eval --manifest $M --plan $X/VOD-E018_wridge_plan --exp-id VOD-A26merge --name wridge_reread --no-controls --max-minutes 60 > $G/c1_wridge.log 2>&1
rc=$?; echo "C1 rc=$rc $(date +%T)"; echo rc=$rc >> $G/c1_wridge.log; [ $rc = 0 ] || exit 11
python $G/rows_eq.py --json $G/c1_wridge.json $X/VOD-A26merge_wridge_reread/vitl-W2401+ridge_dev $X/VOD-E023_wridge_eval/vitl-W2401+ridge_dev | tail -3
[ ${pipestatus[1]} = 0 ] || { echo "C1 NOT IDENTICAL"; exit 12; }
echo "C2 start $(date +%T)"
python $G/heal_reread.py --exp $X/VOD-E022_b1_heal_tied_heads --update 0 --out $X/VOD-A26merge_b1u0_reread --controls off --device mps > $G/c2_b1u0.log 2>&1
rc=$?; echo "C2 rc=$rc $(date +%T)"; echo rc=$rc >> $G/c2_b1u0.log; [ $rc = 0 ] || exit 21
python $G/rows_eq.py --json $G/c2_b1u0.json $X/VOD-A26merge_b1u0_reread/VOD-E022_b1_heal_tied_heads@u0000_dev $X/VOD-E022_b1_heal_tied_heads/harness_reads/VOD-E022_b1_heal_tied_heads@u0000_dev | tail -3
[ ${pipestatus[1]} = 0 ] || { echo "C2 NOT IDENTICAL"; exit 22; }
echo "C1 and C2 IDENTICAL"
