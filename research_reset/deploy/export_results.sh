#!/usr/bin/env bash
# Package everything needed to continue elsewhere: logs, plan/status, evaluations, gate report, preflight (always) and, with --with-weights, the final models.
# Safe to run while training or after a failure/termination.   usage: export_results.sh [--with-weights] [--to DIR]
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh" 2>/dev/null
W=0; TO="$RR_HOME/exports"
while [ $# -gt 0 ]; do case "$1" in --with-weights) W=1; shift;; --to) TO="$2"; shift 2;; *) shift;; esac; done
mkdir -p "$TO"; OUT="$TO/E1_export_$(ts).tar.gz"
EX=(--exclude='checkpoints' --exclude='preflight_ws' --exclude='ws_val'); [ "$W" = 1 ] || EX+=(--exclude='final_model.pt')
tar -czf "$OUT" "${EX[@]}" -C "$(dirname "$RR_RUN")" "$(basename "$RR_RUN")" -C "$RR_HOME" logs 2>/dev/null
sha256sum "$OUT" | tee "$OUT.sha256"; ls -la "$OUT"
log "copy off the machine, e.g.:  scp <this-host>:$OUT .   (checkpoints stay in $RR_RUN/arms/*/checkpoints on the persistent volume)"
