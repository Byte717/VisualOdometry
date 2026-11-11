#!/usr/bin/env bash
# Resume run $RUN from its latest valid checkpoint (optimizer, schedule, data position, RNG).
#   RUN=teacher_v2 scripts/resume_max.sh [--foreground] [extra train args]
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"
[[ -f "$RUN_DIR/checkpoints/latest.pt" || -f "$RUN_DIR/checkpoints/latest.prev.pt" ]] || die "no checkpoint in $RUN_DIR/checkpoints"
if [[ "${1:-}" == "--foreground" ]]; then shift; exec bash "$MAX_REPO/scripts/train_max.sh" --resume "$@"; fi
if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
  [[ -z "$(run_pids)" ]] || die "run $RUN is still running in tmux session $TMUX_SESSION"
  tmux kill-session -t "$TMUX_SESSION"   # only this run's finished session
fi
exec bash "$MAX_REPO/scripts/launch_max.sh" --resume "$@"
