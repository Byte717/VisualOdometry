#!/usr/bin/env bash
# VOD-E034 (Amendment 34 + Addendum 34.1) driver. Stages run in order; any failure or HOLD stops the chain.
#
# Usage: run_e034.sh [--repo DIR] [--device mps|cuda|cpu] [--until STAGE] [--resume STAGE]... [--accept-failures]
#                    [--workers N] [--detach]
# Stages (exit code on failure or HOLD): identity(10) g34b(20) plan(30) fetch(40) g34c(45) read(50) g34d(55)
#   analyze(60) robust(65) verdicts(70).  2 = usage, 11 = another job is running.
# A finished stage (marker in VOD-E034_logs/done/) is skipped; identity (G34a) runs every time.  A stage that left
# partial output and no marker HOLDs; --resume STAGE is the explicit way to continue it.
# Environment: E034_REPO, E034_PYTHON, E034_ACTIVATE (macOS), E034_DEVICE.
set -euo pipefail

STAGES="identity g34b plan fetch g34c read g34d analyze robust verdicts"
N_STAGES=10
CAMPAIGN_REL="DepthModelMax_Research/campaigns/v5_macos_20261216"

SELF_DIR="$(cd "$(dirname "$0")" && pwd -P)"
SELF="$SELF_DIR/$(basename "$0")"

usage() { sed -n '2,11p' "$SELF"; exit 2; }
is_stage() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

ARGS=()
REPO_ARG=""; DEVICE="${E034_DEVICE:-}"; UNTIL=""; RESUME=" "; DETACH=0; ACCEPT=""; WORKERS=4
while [ $# -gt 0 ]; do
  if [ "$1" = "--detach" ]; then DETACH=1; shift; continue; fi
  case "$1" in
    --repo|--device|--until|--resume|--workers)
      [ $# -ge 2 ] || usage
      case "$1" in
        --repo) REPO_ARG="$2" ;;
        --device) DEVICE="$2" ;;
        --until) is_stage "$2" || usage; UNTIL="$2" ;;
        --resume) is_stage "$2" || usage; RESUME="$RESUME$2 " ;;
        --workers) WORKERS="$2" ;;
      esac
      ARGS+=("$1" "$2"); shift 2 ;;
    --accept-failures) ACCEPT="--accept-failures"; ARGS+=("$1"); shift ;;
    *) usage ;;
  esac
done

valid_repo() { [ -d "$1/research_reset/vodepth" ] && [ -d "$1/$CAMPAIGN_REL" ]; }
REPO="${REPO_ARG:-${E034_REPO:-}}"
if [ -z "$REPO" ]; then
  d="$SELF_DIR"
  while [ "$d" != "/" ]; do
    if valid_repo "$d"; then REPO="$d"; break; fi
    d="$(dirname "$d")"
  done
fi
if [ -z "$REPO" ] || ! valid_repo "$REPO"; then
  echo "HOLD: repository root not found (use --repo or E034_REPO)"; exit 2
fi
REPO="$(cd "$REPO" && pwd -P)"
C="$REPO/$CAMPAIGN_REL"; X="$C/experiments"; LOG="$X/VOD-E034_logs"
CONF="$X/VOD-E034_conf_exp1_hyb221"; AN="$X/VOD-E034_analysis"
mkdir -p "$LOG/done"
PIDFILE="$LOG/driver.pid"

other_driver_alive() {
  local p=""
  [ -f "$PIDFILE" ] && p="$(cat "$PIDFILE" 2>/dev/null || true)"
  [ -n "$p" ] && [ "$p" != "$$" ] && kill -0 "$p" 2>/dev/null
}

if [ "$DETACH" = 1 ]; then
  if other_driver_alive; then echo "HOLD: a driver is already running (pid $(cat "$PIDFILE"))"; exit 11; fi
  LAUNCH="nohup"
  command -v setsid >/dev/null 2>&1 && LAUNCH="nohup setsid"
  E034_DETACHED=1 E034_REPO="$REPO" $LAUNCH bash "$SELF" ${ARGS[@]+"${ARGS[@]}"} >>"$LOG/driver.log" 2>&1 </dev/null &
  CHILD=$!
  echo "started detached (pid $CHILD); it survives logout"
  echo "  monitor:   bash \"$SELF_DIR/monitor_e034.sh\" --repo \"$REPO\""
  echo "  follow:    bash \"$SELF_DIR/monitor_e034.sh\" --repo \"$REPO\" --follow 30"
  echo "  full log:  tail -f \"$LOG/driver.log\""
  exit 0
fi

say() {
  local line="[$(date +%H:%M:%S)] $*"
  echo "$line"
  if [ -z "${E034_DETACHED:-}" ]; then echo "$line" >>"$LOG/driver.log"; fi
}

if ! ( set -o noclobber; echo "$$" >"$PIDFILE" ) 2>/dev/null; then
  if other_driver_alive; then echo "HOLD: a driver is already running (pid $(cat "$PIDFILE"))"; exit 11; fi
  echo "$$" >"$PIDFILE"
fi

STARTED="$(date +%Y-%m-%dT%H:%M:%S%z)"
CUR_STAGE="start"; CUR_INDEX=0; CUR_LOG="$LOG/driver.log"; FINISHED=0

write_status() {  # state rc message
  local tmp="$LOG/status.json.tmp.$$" msg
  msg="$(printf '%s' "$3" | tr -d '"\\' | tr '\n' ' ')"
  {
    echo '{'
    echo "  \"phase\": \"$CUR_STAGE\","
    echo "  \"stage_index\": $CUR_INDEX,"
    echo "  \"stages_total\": $N_STAGES,"
    echo "  \"state\": \"$1\","
    echo "  \"rc\": $2,"
    echo "  \"progress\": \"$msg\","
    echo "  \"device\": \"$DEVICE\","
    echo "  \"pid\": $$,"
    echo "  \"log\": \"$CUR_LOG\","
    echo "  \"started\": \"$STARTED\","
    echo "  \"updated\": \"$(date +%Y-%m-%dT%H:%M:%S%z)\""
    echo '}'
  } >"$tmp"
  mv -f "$tmp" "$LOG/status.json"
}

on_exit() {
  local rc=$?
  if [ "$FINISHED" != 1 ]; then
    write_status failed "$rc" "FAIL: driver ended unexpectedly in stage $CUR_STAGE"
    say "FAIL: driver ended unexpectedly in stage $CUR_STAGE rc=$rc"
  fi
}
trap on_exit EXIT

stop() {  # exit-code state message
  write_status "$2" "$1" "$3"
  say "$3"
  echo "rc=$1"
  FINISHED=1
  exit "$1"
}

# A stage runs as a background child that is waited for, so a signal to the driver is handled at once and passed on.
CHILD_PID=""
on_signal() {
  trap '' INT TERM HUP
  if [ -n "$CHILD_PID" ]; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  stop 130 failed "FAIL: driver stopped by a signal in stage $CUR_STAGE"
}
trap on_signal INT TERM HUP

if [ -z "$DEVICE" ]; then
  if [ "$(uname -s)" = Darwin ]; then DEVICE=mps; else DEVICE=cuda; fi
fi
case "$DEVICE" in mps|cuda|cpu) ;; *) stop 2 failed "FAIL: unknown device $DEVICE" ;; esac

if [ -n "${E034_PYTHON:-}" ]; then
  PY="$E034_PYTHON"
elif [ "$(uname -s)" = Darwin ]; then
  ACTIVATE="${E034_ACTIVATE:-/Users/Shared/Code/Globals/globalEnv/bin/activate}"
  [ -f "$ACTIVATE" ] || stop 10 failed "FAIL: no environment at $ACTIVATE (set E034_PYTHON)"
  set +u; . "$ACTIVATE"; set -u
  PY=python
else
  PY=python3
fi
export PYTHONPATH="$REPO" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
cd "$REPO"

if [ -z "${E034_SKIP_PGREP:-}" ] && command -v pgrep >/dev/null 2>&1; then
  BUSY="$(pgrep -fl 'vodepth\.(heal|harness|headfit|scalefit)|read_e033\.py|read_e034\.py|fetch_e034\.py' 2>/dev/null || true)"
  [ -z "$BUSY" ] || stop 11 hold "HOLD: another vodepth job is running (not touched): $BUSY"
fi

nonempty() {
  if [ -d "$1" ]; then [ -n "$(find "$1" -type f 2>/dev/null | head -n 1)" ]; else [ -e "$1" ]; fi
}
resume_flag() { case "$RESUME" in *" $1 "*) echo "--resume" ;; esac; }

run_stage() {  # name index exit-code partial-path description command...
  local name="$1" idx="$2" code="$3" partial="$4" desc="$5" rc=0 marker dev
  shift 5
  CUR_STAGE="$name"; CUR_INDEX="$idx"; CUR_LOG="$LOG/$name.log"
  marker="$LOG/done/$name"
  if [ "$name" != identity ] && [ -f "$marker" ]; then
    dev="$(sed -n 's/^device=//p' "$marker")"
    [ "$dev" = "$DEVICE" ] || stop "$code" hold "HOLD: stage $name was finished on device $dev, this run asks for $DEVICE"
    say "stage $name: already done, skipped"
  else
    if [ -n "$partial" ] && [ -z "$(resume_flag "$name")" ] && nonempty "$partial"; then
      stop "$code" hold "HOLD: stage $name left output in $partial and no done marker; inspect it, then --resume $name"
    fi
    say "stage $name ($idx/$N_STAGES): $desc"
    write_status running null "$desc"
    echo "=== $(date +%Y-%m-%dT%H:%M:%S%z) stage $name device $DEVICE ===" >>"$CUR_LOG"
    set +e
    "$@" >>"$CUR_LOG" 2>&1 &
    CHILD_PID=$!
    wait "$CHILD_PID"
    rc=$?
    CHILD_PID=""
    set -e
    if [ "$rc" = 3 ]; then
      stop "$code" hold "HOLD: stage $name: $(grep 'HOLD' "$CUR_LOG" | tail -n 1) (log $CUR_LOG)"
    elif [ "$rc" != 0 ]; then
      stop "$code" failed "FAIL: stage $name python rc=$rc (log $CUR_LOG)"
    fi
    printf 'device=%s\ntime=%s\n' "$DEVICE" "$(date +%Y-%m-%dT%H:%M:%S%z)" >"$marker.tmp"
    mv -f "$marker.tmp" "$marker"
    say "stage $name: done"
  fi
  if [ "$UNTIL" = "$name" ]; then stop 0 stopped "stopped after stage $name (--until)"; fi
}

say "VOD-E034 driver: repo $REPO device $DEVICE pid $$"

run_stage identity 1 10 "" "G34a identity and pinned inputs" \
  "$PY" "$SELF_DIR/e034lib.py" identity --repo "$REPO" --device "$DEVICE"
run_stage g34b 2 20 "$X/VOD-E034_g34b_device" "G34b device gate: S on dev_select against the E024 row" \
  "$PY" "$SELF_DIR/read_e034.py" g34b --device "$DEVICE" --repo "$REPO" $(resume_flag g34b)
run_stage plan 3 30 "$X/VOD-E034_cohort_plan" "plan the frozen primary groups (metadata only)" \
  "$PY" "$SELF_DIR/plan_e034.py" --repo "$REPO" $(resume_flag plan) $ACCEPT
run_stage fetch 4 40 "$X/VOD-E034_cohort_fetch" "fetch the cohort into data/conf_exp1" \
  "$PY" "$SELF_DIR/fetch_e034.py" --repo "$REPO" --workers "$WORKERS" $(resume_flag fetch) $ACCEPT
run_stage g34c 5 45 "" "G34c cohort gate" \
  "$PY" "$SELF_DIR/g34c_check.py" --repo "$REPO"
run_stage read 6 50 "$CONF" "one-shot read of R, B and S on the cohort" \
  "$PY" "$SELF_DIR/read_e034.py" conf --device "$DEVICE" --repo "$REPO" $(resume_flag read)
run_stage g34d 7 55 "" "G34d rows complete, failed frames counted" \
  "$PY" "$SELF_DIR/e034lib.py" g34d --repo "$REPO"
run_stage analyze 8 60 "$AN" "harness analyze (split train)" \
  "$PY" -m research_reset.vodepth.harness analyze --rows "$CONF" --controls "$CONF" --split train --exp-id VOD-E034 \
  --name analysis --out "$AN" --draws 10000 --boot-seed 20261224 --mask common
run_stage robust 9 65 "$LOG/h34d_robust.json" "robust.py companion (H34d)" \
  "$PY" "$X/VOD-E033_logs/robust.py" "$AN/per_image.csv" hyb221pkg vitl U train "$LOG/h34d_robust.json"
run_stage verdicts 10 70 "$AN/verdicts.json" "registered verdicts" \
  "$PY" "$SELF_DIR/verdicts_e034.py" --repo "$REPO"

stop 0 done "all stages finished; verdicts in $AN/verdicts.txt"
