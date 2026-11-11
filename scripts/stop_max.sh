#!/usr/bin/env bash
# Gracefully stop run $RUN: request a checkpoint-and-exit, wait, and only signal this run's processes.
#   RUN=teacher_v2 scripts/stop_max.sh [--wait SECONDS] [--force]
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"
wait_s=1800; force=0
while [[ $# -gt 0 ]]; do
  case "$1" in --wait) wait_s="$2"; shift 2 ;; --force) force=1; shift ;; *) die "unknown option $1" ;; esac
done
pids=$(run_pids)
[[ -n "$pids" ]] || { info "no running trainer for $RUN_DIR"; exit 0; }
touch "$RUN_DIR/STOP"
info "stop requested ($RUN_DIR/STOP); the trainer saves latest.pt at the next step and exits"
for ((t = 0; t < wait_s; t += 5)); do
  [[ -z "$(run_pids)" ]] && { info "run $RUN stopped cleanly"; exit 0; }
  sleep 5
done
if [[ $force -eq 1 ]]; then
  info "still running after ${wait_s}s; sending SIGTERM to this run's processes only: $(run_pids | tr '\n' ' ')"
  run_pids | xargs -r kill -TERM
else
  info "still running after ${wait_s}s (it may be saving a large checkpoint). Rerun with --force to send SIGTERM."
  exit 1
fi
