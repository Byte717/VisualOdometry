#!/usr/bin/env bash
# GPU startup check (10-20 min).  Stops at the first blocker, keeps the logs, exits non-zero.  Run it on the GPU host AFTER setup_environment.sh and prepare_data.sh (data staged).
#   usage: preflight.sh [cpu]        env: USD_PER_HOUR (price of THIS instance), MAX_USD (your cap)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_venv
DEV="${1:-cuda}"; QUICK=""; [ "$DEV" = cpu ] && QUICK="quick=1"
[ -f "$RR_DATA/DATA_READY" ] || { echo "corpus not prepared (prepare_data.sh pilot)"; exit 2; }
mkdir -p "$RR_RUN"
if run_logged preflight py -W ignore -m research_reset.training.preflight config="${RR_CONFIG:-$REPO/research_reset/configs/experiment_E1.json}" data_root="$RR_DATA" out="$RR_RUN" device="$DEV" $QUICK usd_per_hour="${USD_PER_HOUR:-0}" max_usd="${MAX_USD:-0}" ckpt="$RR_CKPT_VITB"; then
  log "PREFLIGHT PASSED: $RR_RUN/preflight_report.json"; py - <<PY
import json; r=json.load(open("$RR_RUN/preflight_report.json")); print(json.dumps(r.get('projection'),indent=1)); print('complete-step seconds:', r['throughput']['step_s'], 'images/s:', r['throughput']['images_per_s'])
PY
else
  log "PREFLIGHT FAILED. Blocker:"; py -c "import json; print(json.dumps(json.load(open('$RR_RUN/preflight_report.json')).get('blocker'),indent=1))" || true
  log "Logs are in $RR_RUN/preflight.log and $LOGDIR. Do NOT debug on a paid machine: stop the instance and fix offline."; exit 1
fi
