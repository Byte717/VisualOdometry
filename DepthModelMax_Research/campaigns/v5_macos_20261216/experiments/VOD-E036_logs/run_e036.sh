#!/bin/zsh
# VOD-E036 (Amendment 36): the E022 b2 heal with 1000 updates. Usage: run_e036.sh [resume]
# Starts the heal, watches memory, and checks G36a (u0000 equals the b2 u0000 row). Run it under nohup.
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
PY=/Users/Shared/Code/Globals/globalEnv/bin/python
M=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl
X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments
N=VOD-E036_wridge_heal_long; E=$X/$N; L=$X/VOD-E036_logs
REF=$X/VOD-E022_b2_heal_width_heads/harness_reads/VOD-E022_b2_heal_width_heads@u0000_dev
WANT=5191b9f7b90afa7139a49ea807b74719df09cb7659365bc4f69b5c3686e6438f
RES=""; [ "$1" = resume ] && RES="--resume"   # resume: G36a is still checked until it has passed
ID=$(python -B -c 'from research_reset.vodepth import teacher_eval as TE; print(TE.vodepth_digest()["combined"])')
[ "$ID" = "$WANT" ] || { echo "identity $ID != $WANT"; echo "rc=8" >> $L/heal.log; exit 8; }

$PY -m research_reset.vodepth.heal run --exp-dir $E --manifest $M --trunk-source moge-vitl --layout W \
  --width-plan $X/VOD-E018_wridge_plan --match-trainable 27965440 --lr 2e-5 --updates 1000 --reads 0,250,500,1000 \
  --max-hours 9 --project-hours 8.5 --harness-reads --no-probe-reads --seed 0 --device mps --objective heads $RES \
  >> $L/heal.log 2>&1 &
HP=$!; echo $HP > $L/heal.pid; echo "heal pid $HP start $(date +%FT%T)"

swapmb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9]+).*/\1/'; }
freepct() { memory_pressure -Q | sed -nE 's/.*percentage: ([0-9]+)%.*/\1/p'; }
S0=$(swapmb); B=""; bad=0; T0=$(date +%s); checked=0
grep -q "ALL IDENTICAL" $L/g36a.txt 2>/dev/null && checked=1
while kill -0 $HP 2>/dev/null; do
  s=$(swapmb); f=$(freepct)
  [ -z "$B" ] && [ $(( $(date +%s) - T0 )) -ge 600 ] && B=$s
  echo "$(date +%FT%T) free=${f}% swap=${s}M start=${S0}M base10=${B:-none}" >> $L/monitor.log
  # Amendment 36 addendum 36.1: free < 20 %; or swap > minute-10 level + 768 MiB; or swap > launch level + 4096 MiB.
  if [ ${f:-100} -lt 20 ] || [ $((s - S0)) -gt 4096 ] || { [ -n "$B" ] && [ $((s - B)) -gt 768 ]; }; then
    bad=$((bad + 1)); else bad=0; fi
  if [ $bad -ge 3 ]; then
    echo "WATCHDOG STOP $(date +%FT%T) free=${f}% swap=${s}M start=${S0}M base10=${B:-none}" | tee -a $L/monitor.log
    kill $HP; wait $HP; echo "rc=75" >> $L/heal.log; exit 75
  fi
  if [ $checked = 0 ] && grep -q "@u0000: complete" $E/stdout.txt 2>/dev/null; then
    checked=1
    python $X/VOD-A26merge_logs/rows_eq.py --ignore-model --json $L/g36a.json $E/harness_reads/${N}@u0000_dev $REF > $L/g36a.txt 2>&1
    if ! grep -q "ALL IDENTICAL" $L/g36a.txt; then
      echo "G36a FAILED $(date +%FT%T)"; tail -3 $L/g36a.txt; kill $HP; wait $HP; echo "rc=30" >> $L/heal.log; exit 30
    fi
    echo "G36a pass $(date +%FT%T)"
  fi
  sleep 60
done
wait $HP; rc=$?; echo "heal rc=$rc $(date +%FT%T)"; echo "rc=$rc" >> $L/heal.log; exit $rc
