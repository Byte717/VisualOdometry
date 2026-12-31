#!/usr/bin/env bash
# VOD-E035 monitor (read-only).  Usage: monitor_e035.sh [--repo DIR] [--smoke] [--follow [SECONDS]]
set -u
CAMPAIGN_REL="DepthModelMax_Research/campaigns/v5_macos_20261216"
SELF_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO="${E035_REPO:-}"; FOLLOW=""; SMOKE=0
usage() { echo "usage: monitor_e035.sh [--repo DIR] [--smoke] [--follow [SECONDS]]"; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) [ $# -ge 2 ] || usage; REPO="$2"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    --follow) if [ $# -ge 2 ] && [ "${2#--}" = "$2" ]; then FOLLOW="$2"; shift 2; else FOLLOW=30; shift; fi
      case "$FOLLOW" in ''|0*|*[!0-9]*) usage ;; esac ;;
    *) usage ;;
  esac
done
if [ "$SMOKE" = 1 ]; then LOG="${E035_SMOKE_DIR:-$SELF_DIR/smoke}/SMOKE_NOT_REGISTERED/logs"
elif [ -n "$REPO" ]; then LOG="$REPO/$CAMPAIGN_REL/experiments/VOD-E035_logs"
else LOG="$SELF_DIR"; fi
[ -d "$LOG" ] || { echo "no log folder $LOG (use --repo)"; exit 2; }
field() { sed -n "s/^ *\"$2\": \(.*\)\$/\1/p" "$LOG/$1" 2>/dev/null | sed 's/,$//; s/^"//; s/"$//'; }
show() {
  echo "---- VOD-E035 $(date +%Y-%m-%dT%H:%M:%S%z) ----"
  if [ ! -f "$LOG/status.json" ]; then echo "not started"; return; fi
  echo "stage $(field status.json stage_index)/$(field status.json stages_total): $(field status.json stage)   state: $(field status.json state)   rc: $(field status.json rc)"
  echo "message: $(field status.json message)"
  echo "started: $(field status.json started)   updated: $(field status.json updated)"
  if [ -f "$LOG/progress.json" ]; then
    echo "progress of $(field progress.json stage): $(field progress.json done)/$(field progress.json total) $(field progress.json what) at $(field progress.json t)"
  fi
  local pid; pid="$(cat "$LOG/driver.pid" 2>/dev/null || true)"
  if [ -n "$pid" ] && ps -o command= -p "$pid" 2>/dev/null | grep -q 'run_e035\.sh'; then echo "driver pid $pid: ALIVE"
  else echo "driver: NOT RUNNING"; fi
  echo "memory: $(memory_pressure -Q 2>/dev/null | tail -n 1); swap: $(sysctl -n vm.swapusage 2>/dev/null)"
  local cur; cur="$(field status.json log)"
  if [ -f "$cur" ]; then echo "---- last 20 lines of $cur ----"; tail -n 20 "$cur"; fi
  echo "---- HOLD / FAIL / STOP lines ----"
  grep -hE 'HOLD|FAIL|STOP' "$LOG/driver.log" 2>/dev/null | tail -n 8
}
if [ -z "$FOLLOW" ]; then show; else while true; do show; sleep "$FOLLOW"; done; fi
