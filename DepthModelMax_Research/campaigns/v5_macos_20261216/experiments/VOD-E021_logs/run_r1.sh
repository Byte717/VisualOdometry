#!/bin/zsh
# VOD-E021 R1 per Amendment 26 §3: 3 invocations (--stop-after-updates 2000, then --resume), identity a793bdb9.
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments
M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl
LOG=$X/VOD-E021_logs; mkdir -p $LOG
ID=$(python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = a793bdb9afc7e39da657359f95dfe97fa642de92d2af26c4cdebd3631cb3f95c ] || { echo "identity changed: $ID"; exit 8; }
CMD=(python -m research_reset.vodepth.headfit run --exp-dir $X/VOD-E021_r1_headfit --manifest $M
  --subject vitl
  --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json
  --subject heal:$X/VOD-E022_b2_heal_width_heads@u0250
  --subject width:$X/VOD-E018_wridge_plan
  --subject width:$X/VOD-E014_harness_plan
  --weight-ref SW-Wflap-uniform+bc --device mps --stop-after-updates 2000)
for i in 1 2 3; do
  echo "inv $i start $(date +%T)"
  if [ $i = 1 ]; then "${CMD[@]}" >> $LOG/r1_inv$i.log 2>&1; else "${CMD[@]}" --resume >> $LOG/r1_inv$i.log 2>&1; fi
  rc=$?; echo "inv $i rc=$rc $(date +%T)"
  [ $rc = 0 ] && { echo "R1 complete"; exit 0; }
  [ $rc = 3 ] || { echo "R1 stopped with rc=$rc"; exit $rc; }
  grep -q "disk cap\|memory\|swap" <(tail -5 $LOG/r1_inv$i.log) && { echo "guard stop, not continuing"; exit 3; }
done
echo "R1: three invocations done"
