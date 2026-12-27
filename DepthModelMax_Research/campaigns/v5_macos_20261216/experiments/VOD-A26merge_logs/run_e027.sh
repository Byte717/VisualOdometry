#!/bin/zsh
# VOD-E027 (Amendment 26 section 6; Amendment 28 section 4): b1 + --mask-weight-max 1, identity a1671169.
# G27a is checked as soon as weights.json exists; a failure stops the run before its first dev read (Amendment 28 s4).
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments
G=$X/VOD-A26merge_logs
E=$X/VOD-E027_b1c_heal_tied_heads_wm1
LOG=$X/VOD-E027_logs; mkdir -p $LOG
ID=$(python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f ] || { echo "identity changed: $ID"; exit 8; }
RES=""; [ "$1" = resume ] && RES="--resume"
python -m research_reset.vodepth.heal run --exp-dir $E --manifest DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl --trunk-source moge-vitl --layout F9 --rank 101 --init aligned+split --whiten on --stats-images 48 --tie-metric ps --rank-map $X/VOD-E020_wf_ps/rank_map.json --lr 2e-5 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --device mps --objective heads --mask-weight-max 1 $RES >> $LOG/heal.log 2>&1 &
HP=$!
echo "heal pid $HP start $(date +%T)"
if [ -z "$RES" ]; then
  while kill -0 $HP 2>/dev/null && [ ! -f $E/weights.json ]; do sleep 10; done
  if [ -f $E/weights.json ]; then
    python $G/g27a.py $E $X/VOD-E022_b1_heal_tied_heads > $LOG/g27a.json 2>&1
    if ! grep -q '"G27a": "pass"' $LOG/g27a.json; then
      echo "G27a FAILED at $(date +%T): stopping heal pid $HP before its first dev read"; kill $HP; wait $HP; exit 30
    fi
    echo "G27a pass $(date +%T)"
  fi
fi
wait $HP; rc=$?
echo "heal rc=$rc $(date +%T)"; echo "rc=$rc" >> $LOG/heal.log
exit $rc
