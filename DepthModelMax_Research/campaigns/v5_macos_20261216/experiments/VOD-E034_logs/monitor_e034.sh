#!/usr/bin/env bash
# VOD-E034 monitor (read-only).  Usage: monitor_e034.sh [--repo DIR] [--follow SECONDS]
set -u

CAMPAIGN_REL="DepthModelMax_Research/campaigns/v5_macos_20261216"
SELF_DIR="$(cd "$(dirname "$0")" && pwd -P)"
REPO="${E034_REPO:-}"; FOLLOW=""
usage() { echo "usage: monitor_e034.sh [--repo DIR] [--follow SECONDS]"; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --repo)
      [ $# -ge 2 ] && [ -n "$2" ] || usage
      REPO="$2"; shift 2 ;;
    --follow)
      if [ $# -ge 2 ] && [ "${2#--}" = "$2" ]; then FOLLOW="$2"; shift 2; else FOLLOW=30; shift; fi
      case "$FOLLOW" in ''|0*|*[!0-9]*) usage ;; esac ;;
    *) usage ;;
  esac
done
if [ -z "$REPO" ]; then
  d="$SELF_DIR"
  while [ "$d" != "/" ]; do
    if [ -d "$d/research_reset/vodepth" ] && [ -d "$d/$CAMPAIGN_REL" ]; then REPO="$d"; break; fi
    d="$(dirname "$d")"
  done
fi
LOG="$REPO/$CAMPAIGN_REL/experiments/VOD-E034_logs"
if [ -z "$REPO" ] || [ ! -d "$LOG" ]; then echo "no VOD-E034_logs found (use --repo)"; exit 2; fi

field() { sed -n "s/^  \"$1\": \(.*\)\$/\1/p" "$LOG/status.json" 2>/dev/null | sed 's/,$//; s/^"//; s/"$//'; }

show() {
  echo "---- VOD-E034 $(date +%Y-%m-%dT%H:%M:%S%z) ----"
  if [ ! -f "$LOG/status.json" ]; then
    echo "no status.json yet"
  else
    echo "stage $(field stage_index)/$(field stages_total): $(field phase)   state: $(field state)   rc: $(field rc)"
    echo "progress: $(field progress)"
    echo "device: $(field device)   started: $(field started)   updated: $(field updated)"
  fi
  PID="$(cat "$LOG/driver.pid" 2>/dev/null || true)"
  if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then echo "driver pid $PID: ALIVE"
  else echo "driver pid ${PID:-unknown}: not running"; fi
  CUR="$(field log)"
  if [ -n "$CUR" ] && [ -f "$CUR" ]; then
    echo "---- last 25 lines of $CUR ----"
    tail -n 25 "$CUR"
  fi
  echo "---- HOLD / FAIL lines ----"
  { grep -hE 'HOLD|FAIL' "$LOG/driver.log" 2>/dev/null
    if [ -n "$CUR" ] && [ "$CUR" != "$LOG/driver.log" ]; then grep -hE 'HOLD|FAIL' "$CUR" 2>/dev/null; fi
  } | tail -n 12
}

if [ -z "$FOLLOW" ]; then
  show
else
  while true; do show; sleep "$FOLLOW"; done
fi
