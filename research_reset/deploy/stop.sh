#!/usr/bin/env bash
# Graceful stop: SIGTERM -> the runner saves a resumable checkpoint, writes status and exits.  --kill forces after the grace period.   usage: stop.sh [--kill]
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh" 2>/dev/null
[ -f "$RR_RUN/runner.pid" ] || { echo "no runner.pid"; exit 0; }
PID="$(cat "$RR_RUN/runner.pid")"
kill -0 "$PID" 2>/dev/null || { echo "runner not running"; exit 0; }
log "SIGTERM -> $PID (graceful: checkpoint then exit)"; kill -TERM "$PID"
for i in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || { log "stopped cleanly after ${i}x5 s"; exit 0; }; sleep 5; done
if [ "${1:-}" = "--kill" ]; then log "grace period over: SIGKILL"; kill -KILL "$PID"; else log "still running after 5 min (a long evaluation or checkpoint write?). Re-run with --kill to force."; fi
