#!/usr/bin/env bash
# VOD-E035 (Amendment 35) driver.  Runs every stage in order; any failure, HOLD or guard stop ends the chain visibly.
# Run the same command again to continue: finished stages are skipped, unfinished ones resume from their saved parts.
#
# Usage: run_e035.sh [--repo DIR] [--until STAGE] [--detach] [--smoke] [--on-battery]
# Stages: identity folds knockin sw buildcheck fold0 fold1 fold2 gate reads trainread verdicts
#   (identity runs every time; no label or dev frame is opened before the gate stage has written decision.json)
# Exit codes: 0 done, 2 usage, 10 a check failed, 11 another job is running, 12 HOLD (needs a person),
#   13 memory / disk guard stop, 130 signal.  --smoke writes only under SMOKE_NOT_REGISTERED.
# --detach runs all start checks in the foreground first, survives logout, and reports the state the detached run reached.
# Memory: a stage stops below 20 % free memory or above 768 MiB swap growth.  The driver then waits until memory has
#   recovered (55 % free, swap steady, at most 4096 MiB above the first start) and restarts the stage with a new swap
#   baseline, at most 5 times per run.  Finished parts are kept.  A disk stop is final.
# The Mac is kept awake while the driver runs.  On battery power the start is refused unless --on-battery is given.
# Environment: E035_REPO, E035_PYTHON, E035_ACTIVATE, E035_SMOKE_DIR, E035_GUARD_RETRIES (5), E035_WAIT_MAX (7200 s),
#   E035_WAIT_POLL (30 s), E035_SMOKE_BESIDE=1 (smoke only: start although another vodepth job runs).
set -euo pipefail

STAGES="identity folds knockin sw buildcheck fold0 fold1 fold2 gate reads trainread verdicts"
CAMPAIGN_REL="DepthModelMax_Research/campaigns/v5_macos_20261216"
SELF_DIR="$(cd "$(dirname "$0")" && pwd -P)"
SELF="$SELF_DIR/$(basename "$0")"
usage() { sed -n '2,16p' "$SELF"; exit 2; }

REPO="${E035_REPO:-}"; UNTIL=""; DETACH=0; SMOKE=""; BATTERY_OK=0; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) [ $# -ge 2 ] || usage; REPO="$2"; ARGS+=("$1" "$2"); shift 2 ;;
    --until) [ $# -ge 2 ] || usage
      case " $STAGES " in *" $2 "*) UNTIL="$2" ;; *) usage ;; esac
      ARGS+=("$1" "$2"); shift 2 ;;
    --smoke) SMOKE="--smoke"; ARGS+=("$1"); shift ;;
    --on-battery) BATTERY_OK=1; ARGS+=("$1"); shift ;;
    --detach) DETACH=1; shift ;;
    *) usage ;;
  esac
done
valid_repo() { [ -d "$1/research_reset/vodepth" ] && [ -d "$1/$CAMPAIGN_REL" ]; }
if [ -z "$REPO" ]; then
  d="$SELF_DIR"
  while [ "$d" != "/" ]; do
    if valid_repo "$d"; then REPO="$d"; break; fi
    d="$(dirname "$d")"
  done
fi
if [ -z "$REPO" ] || ! valid_repo "$REPO"; then echo "HOLD: repository not found (use --repo or E035_REPO)"; exit 2; fi
REPO="$(cd "$REPO" && pwd -P)"
if [ -n "$SMOKE" ]; then LOG="${E035_SMOKE_DIR:-$SELF_DIR/smoke}/SMOKE_NOT_REGISTERED/logs"
else LOG="$REPO/$CAMPAIGN_REL/experiments/VOD-E035_logs"; fi
if [ -z "$SMOKE" ] && [ "$SELF_DIR" != "$LOG" ]; then     # checked before anything is written
  echo "HOLD: a registered run starts only from the installed folder $LOG (this copy is in $SELF_DIR); use --smoke here"
  exit 12
fi
mkdir -p "$LOG/done"
PIDFILE="$LOG/driver.pid"

other_driver_alive() {        # a reused process id is not a driver
  local p=""
  [ -f "$PIDFILE" ] && p="$(cat "$PIDFILE" 2>/dev/null || true)"
  [ -n "$p" ] && [ "$p" != "$$" ] && ps -o command= -p "$p" 2>/dev/null | grep -q 'run_e035\.sh'
}
busy_jobs() {                 # Python interpreters that run a vodepth job; never this driver's own ancestors
  local skip=" $$ " p=$$
  while p="$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')" && [ -n "$p" ] && [ "$p" -gt 1 ]; do skip="$skip$p "; done
  ps -axo pid=,command= | awk -v skip="$skip" '{
    pid = $1; sub(/^ *[0-9]+ +/, ""); split($0, w, " ")
    if (index(skip, " " pid " ") || w[1] !~ /(^|\/)[Pp]ython[0-9.]*$/) next
    if ($0 ~ / -m research_reset\.vodepth\.(heal|harness|headfit|scalefit|p1|teacher_eval)( |$)/ ||
        $0 ~ /[ \/](read_e03[34]|stages_e035)\.py( |$)/) print pid " " substr($0, 1, 160) }'
}
if other_driver_alive; then echo "HOLD: a driver is already running (pid $(cat "$PIDFILE"))"; exit 11; fi
[ "$DETACH" = 1 ] || echo "$$" >"$PIDFILE"     # the foreground part of --detach runs no stage

say() {
  local line="[$(date +%H:%M:%S)] $*"
  echo "$line"
  if [ -z "${E035_DETACHED:-}" ]; then echo "$line" >>"$LOG/driver.log"; fi
}
STARTED="$(date +%Y-%m-%dT%H:%M:%S%z)"; CUR_STAGE="start"; CUR_INDEX=0; CUR_LOG="$LOG/driver.log"; FINISHED=0
N_STAGES="$(echo $STAGES | wc -w | tr -d ' ')"
write_status() {  # state rc message
  local tmp="$LOG/status.json.tmp.$$" msg
  msg="$(printf '%s' "$3" | tr -d '"\\' | tr '\n' ' ')"
  printf '{\n  "stage": "%s",\n  "stage_index": %s,\n  "stages_total": %s,\n  "state": "%s",\n  "rc": %s,\n  "message": "%s",\n  "smoke": "%s",\n  "pid": %s,\n  "log": "%s",\n  "started": "%s",\n  "updated": "%s"\n}\n' \
    "$CUR_STAGE" "$CUR_INDEX" "$N_STAGES" "$1" "$2" "$msg" "${SMOKE:-no}" "$$" "$CUR_LOG" "$STARTED" \
    "$(date +%Y-%m-%dT%H:%M:%S%z)" >"$tmp"
  mv -f "$tmp" "$LOG/status.json"
}
stop() {  # exit-code state message
  write_status "$2" "$1" "$3"; say "$3"; FINISHED=1; exit "$1"
}
on_exit() {
  local rc=$?
  if [ "$(cat "$PIDFILE" 2>/dev/null || true)" = "$$" ]; then rm -f "$PIDFILE"; fi
  if [ "$FINISHED" != 1 ]; then
    write_status failed "$rc" "FAIL: driver ended unexpectedly in stage $CUR_STAGE"
    say "FAIL: driver ended unexpectedly in stage $CUR_STAGE rc=$rc"
  fi
}
trap on_exit EXIT
CHILD_PID=""
on_signal() {
  trap '' INT TERM HUP
  if [ -n "$CHILD_PID" ]; then kill -TERM "$CHILD_PID" 2>/dev/null || true; wait "$CHILD_PID" 2>/dev/null || true; fi
  stop 130 failed "FAIL: driver stopped by a signal in stage $CUR_STAGE (run again to continue)"
}
trap on_signal INT TERM HUP

if [ -n "${E035_PYTHON:-}" ]; then PY="$E035_PYTHON"
else
  ACTIVATE="${E035_ACTIVATE:-/Users/Shared/Code/Globals/globalEnv/bin/activate}"
  [ -f "$ACTIVATE" ] || stop 10 failed "FAIL: no environment at $ACTIVATE"
  set +u; . "$ACTIVATE"; set -u
  PY=python
fi
export E035_REPO="$REPO" PYTHONPATH="$REPO" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
swap_mib() { sysctl -n vm.swapusage | sed 's/.*used = \([0-9]*\).*/\1/'; }
free_pct() { memory_pressure -Q | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p'; }
SWAP_FIRST="$(swap_mib)"; export E035_SWAP0_MIB="$SWAP_FIRST"
cd "$REPO"
BUSY="$(busy_jobs)"
if [ -n "$BUSY" ]; then
  if [ -n "$SMOKE" ] && [ "${E035_SMOKE_BESIDE:-}" = 1 ]; then say "note: smoke run beside another vodepth job: $BUSY"
  else stop 11 hold "HOLD: another vodepth job is running (not touched): $BUSY"; fi
fi
if pmset -g batt 2>/dev/null | grep -q "'Battery Power'"; then
  if [ "$BATTERY_OK" = 1 ] || [ -n "$SMOKE" ]; then say "note: on battery power"
  else stop 12 hold "HOLD: the Mac is on battery power; connect the charger, or start with --on-battery"; fi
fi
run_stage() {                 # args...; output is appended to CUR_LOG; returns the exit code
  local rc
  set +e
  "$PY" -W "ignore::RuntimeWarning" "$SELF_DIR/stages_e035.py" "$@" --repo "$REPO" $SMOKE >>"$CUR_LOG" 2>&1 &
  CHILD_PID=$!
  wait "$CHILD_PID"; rc=$?
  CHILD_PID=""
  set -e
  return $rc
}
log_lines() { if [ -f "$CUR_LOG" ]; then wc -l <"$CUR_LOG" | tr -d ' '; else echo 0; fi; }
reason() {                    # rc first-line: the last message written since then, never one of an earlier run
  local m
  m="$(tail -n "+$(($2 + 1))" "$CUR_LOG" 2>/dev/null | grep -E 'HOLD|FAIL|STOPPED|Error' | tail -n 1 || true)"
  if [ -n "$m" ]; then echo "$m"
  elif [ "$1" -gt 128 ]; then echo "no message; killed by signal $(($1 - 128))"
  else echo "no message"; fi
}

if [ "$DETACH" = 1 ]; then
  CUR_STAGE="identity"; CUR_INDEX=1; CUR_LOG="$LOG/identity.log"; n="$(log_lines)"; rc=0
  echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) start checks before detaching ===" >>"$CUR_LOG"
  run_stage identity || rc=$?
  case "$rc" in
    0) ;;
    3) stop 12 hold "HOLD: not started: $(reason $rc "$n")" ;;
    4|5) stop 13 stopped "GUARD STOP: not started: $(reason $rc "$n")" ;;
    *) stop 10 failed "FAIL: not started: rc=$rc: $(reason $rc "$n")" ;;
  esac
  E035_DETACHED=1 E035_REPO="$REPO" nohup bash "$SELF" ${ARGS[@]+"${ARGS[@]}"} >>"$LOG/driver.log" 2>&1 </dev/null &
  child=$!; state=""; FINISHED=1
  for _ in $(seq 1 30); do    # until the detached run itself has written its state
    sleep 1
    if grep -q "\"pid\": $child," "$LOG/status.json" 2>/dev/null; then
      state="$(sed -n 's/^ *"state": "\(.*\)",$/\1/p' "$LOG/status.json")"
      stage="$(sed -n 's/^ *"stage": "\(.*\)",$/\1/p' "$LOG/status.json")"
      if [ "$state" != running ] || [ "$stage" != identity ]; then break; fi
    fi
    kill -0 "$child" 2>/dev/null || break
  done
  case "$state" in
    running|waiting|done) ;;
    *) if [ "$state" != stopped ] || ! grep -q '"rc": 0,' "$LOG/status.json"; then
         echo "NOT RUNNING: the detached driver (pid $child) reached state '${state:-none}'"
         sed -n 's/^ *"message": \(.*\),$/  \1/p' "$LOG/status.json"
         exit 11
       fi ;;
  esac
  echo "detached driver pid $child: state $state, stage $stage; it survives logout"
  echo "  monitor: bash \"$SELF_DIR/monitor_e035.sh\" --repo \"$REPO\"${SMOKE:+ --smoke} --follow 30"
  exit 0
fi

if command -v caffeinate >/dev/null; then caffeinate -i -w $$ >/dev/null 2>&1 </dev/null & fi     # ends with this driver

RETRIES=0; MAX_RETRIES="${E035_GUARD_RETRIES:-5}"; WAIT_MAX="${E035_WAIT_MAX:-7200}"; WAIT_POLL="${E035_WAIT_POLL:-30}"
wait_for_memory() {           # 0: recovered (new swap baseline set), 1: not within WAIT_MAX seconds
  local t0=$SECONDS last free swap other steady=0
  last="$(swap_mib)"
  while [ $((SECONDS - t0)) -lt "$WAIT_MAX" ]; do
    sleep "$WAIT_POLL" & CHILD_PID=$!; wait "$CHILD_PID" || true; CHILD_PID=""
    free="$(free_pct)"; swap="$(swap_mib)"; other="$(busy_jobs)"
    if [ -n "$SMOKE" ] && [ "${E035_SMOKE_BESIDE:-}" = 1 ]; then other=""; fi
    if [ "$free" -ge 55 ] && [ $((swap - last)) -le 64 ] && [ $((swap - SWAP_FIRST)) -le 4096 ] && [ -z "$other" ]; then
      steady=$((steady + 1)); else steady=0; fi
    write_status waiting null "$1; waiting for memory: free $free %, swap $swap MiB (first start $SWAP_FIRST)${other:+, another vodepth job runs}"
    last="$swap"
    if [ "$steady" -ge 3 ]; then export E035_SWAP0_MIB="$swap"; return 0; fi
  done
  return 1
}

say "VOD-E035 driver${SMOKE:+ (SMOKE, not registered)}: repo $REPO pid $$"
for name in $STAGES; do
  CUR_STAGE="$name"; CUR_INDEX=$((CUR_INDEX + 1)); CUR_LOG="$LOG/$name.log"
  if [ -n "$SMOKE" ]; then case "$name" in fold1|fold2) say "stage $name: not part of a smoke run"; continue ;; esac; fi
  rc=6; n="$(log_lines)"
  if [ "$name" != identity ]; then
    write_status running null "checking whether $name is already done"
    rc=0; run_stage check "$name" || rc=$?
  fi
  if [ "$rc" = 0 ]; then say "stage $name: already done and unchanged, skipped"
  elif [ "$rc" = 3 ]; then stop 12 hold "HOLD: stage $name: $(reason $rc "$n") (log $CUR_LOG)"
  elif [ "$rc" != 6 ]; then stop 10 failed "FAIL: check of stage $name rc=$rc: $(reason $rc "$n") (log $CUR_LOG)"
  else
    while :; do
      say "stage $name ($CUR_INDEX/$N_STAGES)"
      write_status running null "running"
      n="$(log_lines)"; rc=0
      echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) stage $name ===" >>"$CUR_LOG"
      run_stage "$name" || rc=$?
      last="$(reason $rc "$n")"
      case "$rc" in
        0) break ;;
        3) stop 12 hold "HOLD: stage $name: $last (log $CUR_LOG)" ;;
        4) if [ "$RETRIES" -ge "$MAX_RETRIES" ]; then
             stop 13 stopped "GUARD STOP: stage $name: $last (log $CUR_LOG); $RETRIES restarts used; free memory, then run the same command again"
           fi
           RETRIES=$((RETRIES + 1))
           say "GUARD STOP: stage $name: $last; waiting for memory, then restart $RETRIES of $MAX_RETRIES"
           wait_for_memory "guard stop in $name, restart $RETRIES of $MAX_RETRIES" ||
             stop 13 stopped "GUARD STOP: stage $name: $last (log $CUR_LOG); memory did not recover in $WAIT_MAX s; run the same command again" ;;
        5) stop 13 stopped "GUARD STOP: stage $name: $last (log $CUR_LOG)" ;;
        *) stop 10 failed "FAIL: stage $name rc=$rc: $last (log $CUR_LOG)" ;;
      esac
    done
    say "stage $name: done"
  fi
  if [ "$UNTIL" = "$name" ]; then stop 0 stopped "stopped after stage $name (--until)"; fi
done
stop 0 done "all stages finished"
