#!/bin/zsh
# A32 merge: --tie-lr (staging vodstage7) -> live, after VOD-E030 has exited. Stops on any mismatch.
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
S=/private/tmp/claude-502/s/825626827942/scratchpad/vodstage7/research_reset/vodepth; L=research_reset/vodepth
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments; G=$X/VOD-A32merge_logs; OLD=$X/VOD-A26merge_logs; mkdir -p $G
ident() { PYTHONDONTWRITEBYTECODE=1 python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])'; }
pgrep -f "research_reset\.vodepth\.(heal|harness|headfit|scalefit)" >/dev/null && { echo "a vodepth job is running"; exit 2; }
[ "$(ident)" = 3f8dde86d7885a495715a9fe37cea3c4287b37b95be80ce782318918f1a1cb96 ] || { echo "live identity changed"; exit 3; }
[ "$(shasum -a 256 $L/heal.py | cut -c1-16)" = bb5212d9f02c1dbc ] || { echo "live heal.py changed"; exit 3; }
[ "$(shasum -a 256 $S/heal.py | cut -c1-16)" = 43753645094c34c7 ] || { echo "staged heal.py changed"; exit 3; }
[ "$(shasum -a 256 $S/tests/test_heal_tielr.py | cut -c1-16)" = 1fa7016f28d2e13b ] || { echo "staged test changed"; exit 3; }
[ -e $L/tests/test_heal_tielr.py ] && { echo "test already live"; exit 3; }
# exactly two files differ between staging and live (caches excluded)
D=$(diff -rq -x __pycache__ -x .pytest_cache research_reset $S/../../research_reset 2>&1 | grep -v "^Only in $S/../../research_reset/vodepth/tests: test_heal_tielr.py" | grep -v "^Files research_reset/vodepth/heal.py and ")
[ -z "$D" ] || { echo "unexpected differences:"; echo "$D"; exit 4; }
cp $S/heal.py $L/heal.py; cp $S/tests/test_heal_tielr.py $L/tests/test_heal_tielr.py
ID=$(ident); echo "identity $ID" | tee $G/identity.txt
for f in heal heal_x heal_x_review_a heal_tielr harness headfit scalefit teacher_eval vod_prereg memprofile tying; do
  echo "$f: $(OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider $L/tests/test_$f.py 2>&1 | tail -1)"
done 2>&1 | tee $G/live_tests.log
grep -E "failed|error" $G/live_tests.log && { echo "TESTS FAILED: restore heal.py from VOD-code_snapshots/vodepth_20261226T0920.tgz and remove tests/test_heal_tielr.py"; exit 5; }
T=$(date +%Y%m%dT%H%M); tar --exclude __pycache__ -czf $X/VOD-code_snapshots/vodepth_$T.tgz -C research_reset vodepth
(cd $X/VOD-code_snapshots && shasum -a 256 vodepth_$T.tgz >> SHA256SUMS && tail -1 SHA256SUMS) | tee $G/snapshot.txt
# C2: default path still rebuilds b1@u0 bit-identically (one MPS job)
python $OLD/heal_reread.py --exp $X/VOD-E022_b1_heal_tied_heads --update 0 --out $X/VOD-A32merge_b1u0_reread --controls off --device mps > $G/c2_b1u0.log 2>&1 || { echo "C2 run failed"; exit 6; }
python $OLD/rows_eq.py --json $G/c2_b1u0.json $X/VOD-A32merge_b1u0_reread/VOD-E022_b1_heal_tied_heads@u0000_dev $X/VOD-E022_b1_heal_tied_heads/harness_reads/VOD-E022_b1_heal_tied_heads@u0000_dev | tail -1 | tee $G/c2_result.txt
grep -q "ALL IDENTICAL" $G/c2_result.txt || { echo "C2 NOT IDENTICAL"; exit 7; }
echo "MERGE OK $ID"
