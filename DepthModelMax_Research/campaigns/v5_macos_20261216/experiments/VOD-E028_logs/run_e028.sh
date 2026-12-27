#!/bin/zsh
# VOD-E028 (Amendment 26 s7, 27 s3, 28 s5, 29 s3), identity a1671169. Usage: run_e028.sh fits | reads
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments
M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl
PY=/Users/Shared/Code/Globals/globalEnv/bin/python
ID=$(python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f ] || { echo "identity changed: $ID"; exit 8; }
mkdir -p $X/VOD-E028_logs
HT=ST-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0
HREF=$X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev
E028=(--exp-dir $X/VOD-E028_spr --manifest $M --device mps --subject vitl
 --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json
 --subject heal:$X/VOD-E022_b2_heal_width_heads@u0250
 --subject width:$X/VOD-E018_wridge_plan
 --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0
 --subject tied:$X/VOD-E018_wridge_plan:ps:mlp=$X/VOD-E024_composed_cap/composed.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0
 --ref ST-F9r101w+ps+rma7b4c1693e=$X/VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev
 --ref SE-VOD-E022_b2_heal_width_heads-u0250=$X/VOD-E022_b2_heal_width_heads/harness_reads/VOD-E022_b2_heal_width_heads@u0250_dev
 --ref SW-Wobs-global+ridge=$X/VOD-E018_ladder_eval/vitl-W2401+ridge_dev
 --ref ST-F9r101w+ps+rma7b4c1693e+wb0=$X/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev
 --ref $HT=$HREF --e003 $X/VOD-E003_teacher_baselines)
if [ "$1" = fits ]; then
  echo "F1 start $(date +%T)"; $PY -m research_reset.vodepth.scalefit run "${E028[@]}" --fits-only > $X/VOD-E028_logs/fits.log 2>&1; rc=$?
  echo "rc=$rc" >> $X/VOD-E028_logs/fits.log; echo "F1 rc=$rc $(date +%T)"; exit $rc
elif [ "$1" = reads ]; then
  echo "R1 start $(date +%T)"; $PY -m research_reset.vodepth.scalefit run "${E028[@]}" --resume > $X/VOD-E028_logs/reads.log 2>&1; rc=$?
  echo "rc=$rc" >> $X/VOD-E028_logs/reads.log; echo "R1 rc=$rc $(date +%T)"; exit $rc
fi
