#!/usr/bin/env bash
# Start / resume / plan the experiment.  REQUIRES an explicit spending cap; refuses without a passed preflight.  Detached (survives SSH logout).
#   train.sh plan  --max-usd 60 --usd-per-hour 1.99          print the plan (tier, runs, projected hours/$) without training
#   train.sh start --max-usd 60 --usd-per-hour 1.99 [--tier auto|full|lite|short]    the OWNER's approval of the spend = running this command
#   train.sh start --max-hours 24                              own hardware: cap by hours
# Re-running `start` resumes (finished arms are skipped; the cap is CUMULATIVE across restarts).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_venv
CMD="${1:-}"; shift || true
MAXUSD=0; RATE=0; MAXH=0; TIER=auto
while [ $# -gt 0 ]; do case "$1" in --max-usd) MAXUSD="$2"; shift 2;; --usd-per-hour) RATE="$2"; shift 2;; --max-hours) MAXH="$2"; shift 2;; --tier) TIER="$2"; shift 2;; *) echo "unknown arg $1"; exit 2;; esac; done
[ "$MAXUSD" != 0 ] || [ "$MAXH" != 0 ] || { echo "give an explicit cap: --max-usd N --usd-per-hour R, or --max-hours H"; exit 2; }
[ -f "$RR_RUN/preflight_report.json" ] || { echo "no preflight report: run deploy/preflight.sh"; exit 2; }
py -c "import json,sys; r=json.load(open('$RR_RUN/preflight_report.json')); sys.exit(0 if (r['passed'] and not r.get('quick')) else 1)" || { echo "preflight did not pass (or was a CPU quick run): refuse to train"; exit 2; }
ARGS=(config="${RR_CONFIG:-$REPO/research_reset/configs/experiment_E1.json}" data_root="$RR_DATA" out="$RR_RUN" device=cuda preflight="$RR_RUN/preflight_report.json" max_usd="$MAXUSD" usd_per_hour="$RATE" max_hours="$MAXH" tier="$TIER" ckpt="$RR_CKPT_VITB")
case "$CMD" in
  plan) py -W ignore -m research_reset.training.run_experiment "${ARGS[@]}" plan_only=1 ;;
  start|resume)
    if [ -f "$RR_RUN/runner.pid" ] && kill -0 "$(cat "$RR_RUN/runner.pid")" 2>/dev/null; then echo "already running (PID $(cat "$RR_RUN/runner.pid")): use status.sh"; exit 0; fi
    py -W ignore -m research_reset.training.run_experiment "${ARGS[@]}" plan_only=1 || { echo "plan refused (see above): raise the cap or choose --tier"; exit 4; }
    LOG="$LOGDIR/$(ts)_train.log"
    nohup setsid bash -c "cd '$REPO' && '$RR_VENV/bin/python' -W ignore -m research_reset.training.run_experiment ${ARGS[*]} >> '$LOG' 2>&1; echo \"exit=\$?\" >> '$RR_RUN/runner.exit'" > /dev/null 2>&1 &
    echo $! > "$RR_RUN/runner.pid"; ln -sf "$LOG" "$RR_RUN/train.log"
    log "started detached (PID $(cat "$RR_RUN/runner.pid")); log $LOG; monitor: deploy/status.sh ; stop: deploy/stop.sh" ;;
  *) echo "usage: $0 plan|start|resume --max-usd N --usd-per-hour R | --max-hours H [--tier T]"; exit 2 ;;
esac
