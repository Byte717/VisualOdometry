#!/usr/bin/env bash
# Start training in a detached tmux session that survives SSH disconnects.
#   RUN=teacher_v2 scripts/launch_max.sh [train args...]
# Attach: tmux attach -t vomax-$RUN   Detach again: Ctrl-b then d
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"
command -v tmux >/dev/null || die "tmux is required"
tmux has-session -t "$TMUX_SESSION" 2>/dev/null && die "tmux session $TMUX_SESSION already exists (attach with: tmux attach -t $TMUX_SESSION)"
[[ -z "$(run_pids)" ]] || die "trainer processes for $RUN_DIR already running: $(run_pids | tr '\n' ' ')"
if [[ " $* " != *" --resume "* && -f "$RUN_DIR/checkpoints/latest.pt" ]]; then
  die "$RUN_DIR already has a checkpoint; use scripts/resume_max.sh or choose another RUN"
fi
private_dir "$RUN_DIR"
cmd=$(printf '%q ' env MAX_HOME="$MAX_HOME" MAX_VENV="$MAX_VENV" MAX_DATA="$MAX_DATA" MAX_RUNS="$MAX_RUNS" \
      RUN="$RUN" RUN_DIR="$RUN_DIR" MAX_GPUS="$MAX_GPUS" bash "$MAX_REPO/scripts/train_max.sh" "$@")
tmux new-session -d -s "$TMUX_SESSION" -c "$MAX_REPO" "$cmd; echo '[training process ended; press Enter to close]'; read -r"
tmux set-option -t "$TMUX_SESSION" remain-on-exit on >/dev/null
info "started tmux session $TMUX_SESSION for run $RUN"
echo "  progress: scripts/status_max.sh   attach: tmux attach -t $TMUX_SESSION   stop: scripts/stop_max.sh"
echo "  you can now disconnect SSH; the session keeps running"
