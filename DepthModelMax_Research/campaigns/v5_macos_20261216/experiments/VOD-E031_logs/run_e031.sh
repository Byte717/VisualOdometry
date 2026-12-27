#!/bin/zsh
# VOD-E031 (Amendment 30): b1 exactly, except --lr 4e-6. Identity a1671169.
# G31a (config equal to b1 except lr/paths) is checked when config.json exists; G31b (u0 read IDENTICAL to b1@u0) as
# soon as the u0 harness read is complete. A failure stops the heal (Amendment 30: G31a/G31b failure stops E031).
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments
G=$X/VOD-A26merge_logs
E=$X/VOD-E031_b1_heal_tied_heads_lr4e6
B1=$X/VOD-E022_b1_heal_tied_heads
LOG=$X/VOD-E031_logs; mkdir -p $LOG
ID=$(python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = a1671169fff1c23289e5eefbf12420f2b02dd688b78a5c9f931ab354f7569c8f ] || { echo "identity changed: $ID"; exit 8; }
RES=""; [ "$1" = resume ] && RES="--resume"
python -m research_reset.vodepth.heal run --exp-dir $E --manifest DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl --trunk-source moge-vitl --layout F9 --rank 101 --init aligned+split --whiten on --stats-images 48 --tie-metric ps --rank-map $X/VOD-E020_wf_ps/rank_map.json --lr 4e-6 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --device mps --objective heads $RES >> $LOG/heal.log 2>&1 &
HP=$!
echo "heal pid $HP start $(date +%T)"
if [ -z "$RES" ]; then
  while kill -0 $HP 2>/dev/null && [ ! -f $E/config.json ]; do sleep 10; done
  python3 - $E/config.json $B1/config.json > $LOG/g31a.json <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
skip = {'lr', 'exp_dir', 'ckpt_dir', 'resume'}   # resume: b1's config was rewritten by its resumed invocation
for c in (a, b):                                    # registered-notes: compare without the E027-only cap note
    if isinstance(c.get('registered'), dict):
        c['registered'] = {k: v for k, v in c['registered'].items() if k != 'mask_weight_max'}
diff = sorted(k for k in set(a) | set(b) if k not in skip and a.get(k) != b.get(k))
print(json.dumps({'G31a': 'pass' if not diff and a.get('lr') == 4e-6 and b.get('lr') == 2e-5 else 'fail',
                  'diff_keys': diff, 'lr': [a.get('lr'), b.get('lr')]}, indent=1))
PY
  if ! grep -q '"G31a": "pass"' $LOG/g31a.json; then
    echo "G31a FAILED $(date +%T)"; cat $LOG/g31a.json; kill $HP; wait $HP; exit 31
  fi
  echo "G31a pass $(date +%T)"
  U0=$E/harness_reads/VOD-E031_b1_heal_tied_heads_lr4e6@u0000_dev
  while kill -0 $HP 2>/dev/null && ! grep -q "@u0000: complete" $E/stdout.txt 2>/dev/null; do sleep 15; done
  if kill -0 $HP 2>/dev/null; then
    python $G/rows_eq.py --ignore-model --json $LOG/g31b.json $U0 $B1/harness_reads/VOD-E022_b1_heal_tied_heads@u0000_dev > $LOG/g31b.txt 2>&1
    if ! grep -q "ALL IDENTICAL" $LOG/g31b.txt; then
      echo "G31b FAILED $(date +%T)"; tail -3 $LOG/g31b.txt; kill $HP; wait $HP; exit 32
    fi
    echo "G31b pass $(date +%T)"
  fi
fi
wait $HP; rc=$?
echo "heal rc=$rc $(date +%T)"; echo "rc=$rc" >> $LOG/heal.log
exit $rc
