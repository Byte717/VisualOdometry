#!/usr/bin/env bash
# Shared helpers for the deployment scripts (sourced, not executed).  Idempotent; every script writes a timestamped log under $RR_HOME/logs.
set -euo pipefail
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$DEPLOY_DIR/../.." && pwd)"
# Everything that must survive instance termination lives under RR_HOME: point it at a persistent volume / network filesystem.
export RR_HOME="${RR_HOME:-$HOME/rr_work}"
export RR_VENV="${RR_VENV:-$RR_HOME/venv}"
export RR_DATA="${RR_DATA:-$RR_HOME/data}"          # prepared corpus (CPU-prepared; reusable by every GPU instance)
export RR_RUN="${RR_RUN:-$RR_HOME/runs/E1}"         # experiment output (checkpoints, logs, results)
export RR_WEIGHTS="${RR_WEIGHTS:-$RR_HOME/weights}"
export RR_CKPT_VITB="${RR_CKPT_VITB:-$RR_WEIGHTS/moge-2-vitb-normal/model.pt}"
export CUDA_TAG="${CUDA_TAG:-cu126}"                # cu126 (driver >= 525 via minor-version compatibility) | cu128 | cpu
export PYTHON_BIN="${PYTHON_BIN:-python3.10}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
LOGDIR="$RR_HOME/logs"; mkdir -p "$LOGDIR" "$RR_RUN" "$RR_WEIGHTS" "$RR_DATA"
ts() { date -u +%Y%m%dT%H%M%SZ; }
log() { echo "$(date -u +%H:%M:%S) $*"; }
# run_logged <name> <cmd...>: tee into a timestamped log; return the command's exit code (not tee's)
run_logged() { local name="$1"; shift; local f="$LOGDIR/$(ts)_${name}.log"; log "[$name] log: $f"; "$@" 2>&1 | tee "$f"; return "${PIPESTATUS[0]}"; }
py() { "$RR_VENV/bin/python" "$@"; }
need_venv() { [ -x "$RR_VENV/bin/python" ] || { echo "environment missing: run deploy/setup_environment.sh first" >&2; exit 2; }; }
