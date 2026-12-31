#!/bin/zsh
# Whole staged vodepth suite, one file per process, CPU, OMP 2 (A30 integrate track; root vodstage6). Usage: run_suite.sh <logdir> [files...]
source /Users/Shared/Code/Globals/globalEnv/bin/activate
ST=/private/tmp/claude-502/s/825626827942/scratchpad/vodstage6
LOG=$1; shift
mkdir -p $LOG/tmp
cd $ST
FILES=(test_alloc test_calib test_cohort test_e017_contract test_harness test_headfit test_heal test_heal_x test_heal_x_review_a test_memprofile test_prune test_scalefit test_teacher_eval test_teacherdist test_tying test_vod_prereg test_widthprune)
(( $# > 0 )) && FILES=($@)
for f in $FILES; do
  DESEL=()
  [[ $f == test_harness ]] && DESEL=(--deselect research_reset/vodepth/tests/test_harness.py::test_e24fix_mlp_errors_runs_with_modules_on_mps_and_matches_cpu)
  t0=$(date +%s)
  PYTHONPATH=$ST:/Users/Shared/Code/Projects/VisualOdometry PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TMPDIR=$LOG/tmp \
    /usr/bin/time -l python -m pytest -q -p no:cacheprovider -rfEs research_reset/vodepth/tests/$f.py $DESEL > $LOG/$f.log 2> $LOG/$f.time
  rc=$?
  rss=$(grep "maximum resident set size" $LOG/$f.time | awk '{print $1}')
  echo "$f rc=$rc secs=$(( $(date +%s) - t0 )) maxrss=$rss :: $(tail -1 $LOG/$f.log)" >> $LOG/SUMMARY.txt
done
echo DONE >> $LOG/SUMMARY.txt
