#!/bin/zsh
# VOD-E033 (Amendment 33) driver. Stages run in order; any gate failure stops the chain with a non-zero rc line.
# Usage (repo root, detached): nohup zsh <this> [EXPECTED_IDENTITY] > <LOG>/driver.log 2>&1 &
set -u
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONPATH=$PWD OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
C=DepthModelMax_Research/campaigns/v5_macos_20261216; X=$C/experiments; LOG=$X/VOD-E033_logs
SCR=DepthModelMax_Research/.scratch/v5_macos_20261216/vod
OLDM=$SCR/data/native/frames.jsonl
NEWROOT=$SCR/data/conf_mac1
PLAN=$C/manifests/vod_cohort_plan_e033.json
E24=$X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev
G=$X/VOD-E033_g33b_identity
E=$X/VOD-E033_conf_mac1_hyb221
EXPECT=${1:-}
say() { echo "[$(date +%H:%M:%S)] $*"; }
die() { say "STOP $1: $2"; echo "rc=$1"; exit $1; }

ID=$(python -c "from research_reset.vodepth import harness as H; print(H.code_identity())" 2>/dev/null)
say "code identity $ID"
[[ -n "$EXPECT" && "$ID" != "$EXPECT" ]] && die 10 "identity $ID != expected $EXPECT"
pgrep -fl "vodepth\.(heal|harness|headfit|scalefit)|read_e033" | grep -v $$ && die 11 "another vodepth job is running"

# ---- G33a + G33b: package read on the dev manifest reproduces the E024 row
if ! grep -q "ALL IDENTICAL" $LOG/g33b.txt 2>/dev/null; then
  say "G33b read"
  python $LOG/read_e033.py g33b $G > $LOG/g33b_read.log 2>&1; r=$?
  [[ $r -ne 0 ]] && die 20 "g33b read rc=$r (see g33b_read.log)"
  python $X/VOD-A26merge_logs/rows_eq.py --ignore-model --json $LOG/g33b.json $G/hyb221pkg_dev $E24 > $LOG/g33b.txt 2>&1
  grep -q "ALL IDENTICAL" $LOG/g33b.txt || die 21 "G33b FAILED: $(tail -2 $LOG/g33b.txt)"
fi
say "G33a/G33b passed"

# ---- plan (metadata only) and the G33c count check
if [[ ! -f $PLAN ]]; then
  say "plan"
  python -m research_reset.vodepth.cohort plan --exp-dir $X/VOD-E033_cohort_plan --out $PLAN \
    --families ARKitScenes,Argoverse2 --exposed $OLDM --role-cap 431000000 \
    --set ARKitScenes.dev_frames=0 --set Argoverse2.dev_frames=0 \
    --set ARKitScenes.train_unexposed=1 --set Argoverse2.train_unexposed=1 \
    --set ARKitScenes.train_frames=102 --set ARKitScenes.train_per_group=2 \
    --set Argoverse2.train_frames=40 --set Argoverse2.train_per_group=1 > $LOG/plan.log 2>&1; r=$?
  [[ $r -ne 0 ]] && die 30 "plan rc=$r"
fi
python $LOG/g33c_plan.py $PLAN $OLDM $LOG/g33c_plan.json > $LOG/g33c_plan.txt 2>&1 || die 31 "G33c plan check FAILED: $(tail -3 $LOG/g33c_plan.txt)"
say "G33c plan check passed"

# ---- fetch (train role only, new out-root)
if [[ ! -f $NEWROOT/frames.jsonl ]]; then
  say "fetch"
  python -m research_reset.vodepth.cohort fetch --exp-dir $X/VOD-E033_cohort_fetch --plan $PLAN --roles train \
    --families ARKitScenes,Argoverse2 --out-root $NEWROOT --role-cap 431000000 --workers 4 > $LOG/fetch.log 2>&1; r=$?
  [[ $r -ne 0 ]] && die 40 "fetch rc=$r (shortfall or failure; see fetch.log and VOD-E033_cohort_fetch/summary.json)"
fi
python $LOG/g33c_plan.py $PLAN $OLDM $LOG/g33c_fetch.json $NEWROOT/frames.jsonl > $LOG/g33c_fetch.txt 2>&1 || die 41 "G33c fetch check FAILED: $(tail -3 $LOG/g33c_fetch.txt)"
say "G33c fetch check passed"

# ---- the one-shot read: R, B, S on the fresh cohort
say "conf read"
python $LOG/read_e033.py conf $E $NEWROOT/frames.jsonl > $LOG/conf_read.log 2>&1; r=$?
[[ $r -ne 0 ]] && die 50 "conf read rc=$r"

# ---- analysis
say "analyze"
python -m research_reset.vodepth.harness analyze --rows $E --controls $E --split train --exp-id VOD-E033 \
  --name analysis --out $X/VOD-E033_analysis --draws 10000 --boot-seed 20261224 --mask common > $LOG/analyze.log 2>&1; r=$?
[[ $r -ne 0 ]] && die 60 "analyze rc=$r"
python $LOG/robust.py $X/VOD-E033_analysis/per_image.csv hyb221pkg vitl U train $LOG/h33d_robust.json > $LOG/h33d.txt 2>&1 || die 61 "robust rc"
say "done"
echo "rc=0"
