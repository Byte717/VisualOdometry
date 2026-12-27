#!/bin/zsh
# A33 merge: confirmation-split reads (staging vodstage8) -> live. Stops on any mismatch. MPS idle required.
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
S=/private/tmp/claude-502/s/825626827942/scratchpad/vodstage8/research_reset/vodepth; L=research_reset/vodepth
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments; G=$X/VOD-A33merge_logs; mkdir -p $G
ident() { PYTHONDONTWRITEBYTECODE=1 python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])'; }
pgrep -f "research_reset\.vodepth\.(heal|harness|headfit|scalefit)|read_e033" >/dev/null && { echo "a vodepth job is running"; exit 2; }
[ "$(ident)" = 56fb92d8fa58bd10aeed419d86e30fe14ed0140ab35c277e332da3f41b21bd47 ] || { echo "live identity changed"; exit 3; }
[ "$(shasum -a 256 $L/harness.py | cut -c1-16)" = 9f3f4154f2b30d44 ] || { echo "live harness.py changed"; exit 3; }
[ "$(shasum -a 256 $L/cohort.py | cut -c1-16)" = 0eaa26b874a49087 ] || { echo "live cohort.py changed"; exit 3; }
[ "$(shasum -a 256 $S/harness.py | cut -c1-16)" = 95e28347d298a0dc ] || { echo "staged harness.py changed"; exit 3; }
[ "$(shasum -a 256 $S/cohort.py | cut -c1-16)" = 550656eea5674010 ] || { echo "staged cohort.py changed"; exit 3; }
[ "$(shasum -a 256 $S/tests/test_confirm_split.py | cut -c1-16)" = a50681a96dbfb37e ] || { echo "staged test changed"; exit 3; }
[ -e $L/tests/test_confirm_split.py ] && { echo "test already live"; exit 3; }
D=$(diff -rq -x __pycache__ -x .pytest_cache research_reset $S/../../research_reset 2>&1 | grep -v "^Only in .*/vodepth/tests: test_confirm_split.py$" | grep -v "^Files research_reset/vodepth/harness.py and " | grep -v "^Files research_reset/vodepth/cohort.py and ")
[ -z "$D" ] || { echo "unexpected differences:"; echo "$D"; exit 4; }
cp $S/harness.py $L/harness.py; cp $S/cohort.py $L/cohort.py; cp $S/tests/test_confirm_split.py $L/tests/test_confirm_split.py
ID=$(ident); echo "identity $ID" | tee $G/identity.txt
for f in confirm_split cohort harness teacher_eval teacherdist heal heal_x heal_x_review_a heal_tielr headfit scalefit vod_prereg memprofile tying; do
  echo "$f: $(OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider $L/tests/test_$f.py 2>&1 | tail -1)"
done 2>&1 | tee $G/live_tests.log
grep -E "failed|error" $G/live_tests.log && { echo "TESTS FAILED: restore harness.py and cohort.py from VOD-code_snapshots/vodepth_20261226T1040.tgz and remove tests/test_confirm_split.py"; exit 5; }
T=$(date +%Y%m%dT%H%M); tar --exclude __pycache__ -czf $X/VOD-code_snapshots/vodepth_$T.tgz -C research_reset vodepth
(cd $X/VOD-code_snapshots && shasum -a 256 vodepth_$T.tgz >> SHA256SUMS && tail -1 SHA256SUMS) | tee $G/snapshot.txt
echo "MERGE OK $ID"
