#!/bin/zsh
# VOD-E030 / E030b (Amendment 31). Usage: run_e030.sh [e030|e030b] [resume]
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
PY=/Users/Shared/Code/Globals/globalEnv/bin/python
M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments; OLD=$X/VOD-A26merge_logs
HYBREF=$X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev
SPEC="tied:$X/VOD-E018_wridge_plan:ps:mlp=$X/VOD-E024_composed_cap/composed.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0"
ARM=${1:-e030}; RES=""; [ "$2" = resume ] && RES="--resume"
if [ $ARM = e030 ]; then
  N=VOD-E030_hyb221_heal_heads; LRS=(--lr 4e-6); WANT=3f8dde86d7885a495715a9fe37cea3c4287b37b95be80ce782318918f1a1cb96
else
  N=VOD-E032_hyb221_heal_heads_tielr; LRS=(--lr 2e-5 --tie-lr 4e-6); WANT=${E030B_IDENTITY:?set E030B_IDENTITY to the merged tie-lr identity}
fi
E=$X/$N; LOG=$X/VOD-E030_logs/$ARM; mkdir -p $LOG
ID=$(python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = "$WANT" ] || { echo "identity $ID != $WANT"; exit 8; }
$PY -m research_reset.vodepth.heal run --exp-dir $E --manifest $M --trunk-source moge-vitl --layout X --student-spec "$SPEC" --student-ref "$HYBREF" --match-trainable 27965440 --objective heads ${LRS[@]} --warmup 50 --accum 4 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --seed 0 --device mps $RES >> $LOG/heal.log 2>&1 &
HP=$!; echo "heal pid $HP start $(date +%T) arm $ARM"
if [ -z "$RES" ]; then
  while kill -0 $HP 2>/dev/null && ! grep -q "@u0000: complete" $E/stdout.txt 2>/dev/null; do sleep 15; done
  if kill -0 $HP 2>/dev/null; then
    python $OLD/rows_eq.py --ignore-model --json $LOG/g30a.json $E/harness_reads/${N}@u0000_dev $HYBREF > $LOG/g30a.txt 2>&1
    if ! grep -q "ALL IDENTICAL" $LOG/g30a.txt; then echo "G30a FAILED $(date +%T)"; tail -3 $LOG/g30a.txt; kill $HP; wait $HP; exit 30; fi
    echo "G30a pass $(date +%T)"
  fi
fi
wait $HP; rc=$?; echo "heal rc=$rc $(date +%T)"; echo "rc=$rc" >> $LOG/heal.log; exit $rc
