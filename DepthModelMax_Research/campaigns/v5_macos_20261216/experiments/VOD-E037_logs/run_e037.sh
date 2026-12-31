#!/bin/zsh
# VOD-E037 (Amendment 37). Usage: run_e037.sh gate | main [resume]      Run it under nohup; it stays in the foreground.
#   gate  G37a: 3 updates in identity mode against E032's train_log rows 1-3; if they differ, 3 plain heal updates and
#         identity against plain. Writes g37a.json. A finished 3-update folder is reused, never repeated.
#   main  the registered 500 updates. Refused without a passed g37a.json for this driver file.
# Both check G37b (u0000 rows) and G37c (weights.json) while running and stop the heal if one fails.
# Exit: 0 done; heal's own code; 2 usage; 8 identity; 9 precondition; 11 another job; 30 G37b; 31 G37a; 32 G37c;
#       33 a gate run did not end as expected; 75 watchdog.
ROOT=/Users/Shared/Code/Projects/VisualOdometry
cd $ROOT || exit 9
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 E037_REPO=$ROOT
PY=/Users/Shared/Code/Globals/globalEnv/bin/python
SCR=DepthModelMax_Research/.scratch/v5_macos_20261216/vod
M=$SCR/data/native/frames.jsonl
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments
L=$X/VOD-E037_logs
MAIN=VOD-E037_hyb221_heal_gt; GI=VOD-E037_gate_identity; GP=VOD-E037_gate_plain
E032=$X/VOD-E032_hyb221_heal_heads_tielr
REF=$X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev
SPEC=tied:$X/VOD-E018_wridge_plan:ps:mlp=$X/VOD-E024_composed_cap/composed.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0
WANT=5191b9f7b90afa7139a49ea807b74719df09cb7659365bc4f69b5c3686e6438f
COMMON=(--manifest $M --trunk-source moge-vitl --layout X --student-spec $SPEC --student-ref $REF
  --match-trainable 27965440 --objective heads --lr 2e-5 --tie-lr 4e-6 --warmup 50 --accum 4 --updates 500
  --reads 0,250,500 --max-hours 4 --harness-reads --no-probe-reads --seed 0 --device mps)

case "$1:$2" in gate:|main:|main:resume) ;; *) sed -n '2,8p' $0; exit 2;; esac
mkdir -p $L
ID=$($PY -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = "$WANT" ] || { echo "identity $ID != $WANT"; exit 8; }
OTHER=$(ps -Ao pid=,command= | awk '$2 ~ /[Pp]ython[0-9.]*$/ && /-m research_reset\.|heal_gt\.py|e035[a-z0-9]*\.py/ && !/--device cpu/')
[ -z "$OTHER" ] || { echo "another campaign job is running:"; echo "$OTHER"; exit 11; }

swapmb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'; }
freepct() { memory_pressure -Q | sed -nE 's/.*percentage: ([0-9]+)%.*/\1/p'; }
stop_heal() { kill $HP 2>/dev/null; wait $HP; }
rows_logged() { [ -f $X/$1/train_log.csv ] && echo $(( $(wc -l < $X/$1/train_log.csv) - 1 )) || echo 0; }

# G37b and G37c for experiment $1: 0 = passed or not ready yet, else the exit code of the failed gate
run_gates() {
  local E=$X/$1
  if [ $w_ok = 0 ] && [ -f $E/weights.json ]; then
    $PY -B $L/gates_e037.py weights $L/$1.g37c.json $E $E032 || { echo "G37c FAILED $(date +%FT%T)"; return 32; }
    w_ok=1; echo "G37c pass $(date +%FT%T)"
  fi
  if [ $r_ok = 0 ] && grep -q "@u0000: complete" $E/stdout.txt 2>/dev/null; then
    $PY -B $X/VOD-A26merge_logs/rows_eq.py --ignore-model --json $L/$1.g37b.json $E/harness_reads/$1@u0000_dev $REF > $L/$1.g37b.txt 2>&1
    grep -q "^ALL IDENTICAL" $L/$1.g37b.txt || { echo "G37b FAILED $(date +%FT%T)"; tail -3 $L/$1.g37b.txt; return 30; }
    r_ok=1; echo "G37b pass $(date +%FT%T)"
  fi
  return 0
}

# launch NAME COMMAND...: runs it, watches memory (Addendum 36.1) and the gates; sets rc to heal's exit code
launch() {
  local N=$1; shift
  local g S0 B="" bad=0 T0 s f
  w_ok=0; r_ok=0
  S0=$(swapmb); T0=$(date +%s)
  "$@" >> $L/$N.log 2>&1 &
  HP=$!; echo $HP > $L/heal.pid; echo "$N pid $HP start $(date +%FT%T)"
  trap 'echo "wrapper stopped"; stop_heal; exit 143' TERM INT
  caffeinate -i -w $HP &
  while kill -0 $HP 2>/dev/null; do
    s=$(swapmb); f=$(freepct)
    [ -z "$B" ] && [ $(( $(date +%s) - T0 )) -ge 600 ] && B=$s
    echo "$(date +%FT%T) $N free=${f}% swap=${s}M start=${S0}M base10=${B:-none}" >> $L/monitor.log
    # free < 20 %; or swap > minute-10 level + 768 MiB; or swap > launch level + 4096 MiB; three samples in a row
    if [ ${f:-100} -lt 20 ] || [ $((s - S0)) -gt 4096 ] || { [ -n "$B" ] && [ $((s - B)) -gt 768 ]; }; then
      bad=$((bad + 1)); else bad=0; fi
    if [ $bad -ge 3 ]; then
      echo "WATCHDOG STOP $(date +%FT%T) free=${f}% swap=${s}M start=${S0}M base10=${B:-none}" | tee -a $L/monitor.log
      stop_heal; echo "rc=75" >> $L/$N.log; exit 75
    fi
    run_gates $N; g=$?
    [ $g = 0 ] || { stop_heal; echo "rc=$g" >> $L/$N.log; exit $g; }
    sleep 60
  done
  wait $HP; rc=$?
  trap - TERM INT
  echo "$N heal rc=$rc $(date +%FT%T)"; echo "rc=$rc" >> $L/$N.log
  run_gates $N; g=$?          # a short run can end between two samples
  [ $g = 0 ] || exit $g
}

# a gate run: heal ends --stop-after-updates with KeyboardInterrupt: status interrupted, exit 130, latest.pt saved
gate_run() {
  local N=$1; shift
  if [ $(rows_logged $N) = 3 ]; then            # a reused folder must still pass G37b and G37c
    echo "$N: 3 updates already logged, reused"; w_ok=0; r_ok=0
    run_gates $N || exit $?
    [ $w_ok$r_ok = 11 ] || { echo "$N: G37b/G37c could not be evaluated"; exit 33; }
    return
  fi
  if [ -e $X/$N ]; then echo "$X/$N exists without 3 updates: move it and its checkpoint folder aside first"; exit 9; fi
  launch $N "$@" run --exp-dir $X/$N $COMMON --stop-after-updates 3
  if [ $rc != 130 ] || [ $(rows_logged $N) != 3 ] || ! grep -q -- '--stop-after-updates 3' $X/$N/summary.json \
     || [ $w_ok$r_ok != 11 ]; then
    echo "$N did not end as expected (rc $rc, $(rows_logged $N) rows, G37c $w_ok, G37b $r_ok)"; exit 33
  fi
}
# deleted (and logged) before a run, Amendment 37 sections 6 and 10. This script deletes nothing.
must_be_gone() {
  local left=0 p
  for p in "$@"; do [ -e $p ] && { echo "delete and log first: $ROOT/$p"; left=1; }; done
  [ $left = 0 ] || exit 9
}
must_be_gone $SCR/checkpoints/heal/VOD-E036_wridge_heal_long/latest.pt      # also for the gate: 25e9 B scratch cap
SHA=$(shasum -a 256 $L/heal_gt.py | cut -d' ' -f1)

if [ $1 = gate ]; then
  verdict() {
    echo "{\"gate\": \"G37a\", \"verdict\": \"$1\", \"driver_sha256\": \"$SHA\", \"time\": \"$(date +%FT%T%z)\"}" > $L/g37a.json
    echo "G37a $1"
  }
  gate_run $GI $PY -B $L/heal_gt.py --gt-mode identity
  grep -q "\"$SHA\"" $X/$GI/gt_config.json || { echo "$GI was run by another version of heal_gt.py"; exit 9; }
  $PY -B $L/gates_e037.py log $L/g37a_vs_e032.json $X/$GI $E032; g=$?
  [ $g = 0 ] && { verdict pass; exit 0; }
  [ $g = 1 ] || exit 33
  echo "identity mode differs from E032: running plain heal"
  gate_run $GP $PY -B -m research_reset.vodepth.heal
  $PY -B $L/gates_e037.py log $L/g37a_vs_plain.json $X/$GI $X/$GP; g=$?
  [ $g = 0 ] && { verdict pass_e032_not_matched; echo "H37b is descriptive"; exit 0; }
  [ $g = 1 ] || exit 33
  verdict fail; exit 31
fi

grep -q '"verdict": "pass' $L/g37a.json 2>/dev/null && grep -q "$SHA" $L/g37a.json || {
  echo "no passed g37a.json for this heal_gt.py: run '$0 gate' first"; exit 9; }
must_be_gone $SCR/{checkpoints/heal,cache/teacher_eval/heal}/{$GI,$GP}
RES=(); [ "$2" = resume ] && RES=(--resume)
launch $MAIN $PY -B $L/heal_gt.py --gt-mode correct run --exp-dir $X/$MAIN $COMMON $RES
[ $rc = 0 ] && [ $w_ok$r_ok != 11 ] && { echo "run finished but G37b/G37c were not evaluated"; exit 33; }
exit $rc
