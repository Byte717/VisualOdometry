#!/usr/bin/env bash
# Show process, step, losses, validation, checkpoints, and GPU usage for run $RUN.
#   RUN=teacher_v2 scripts/status_max.sh [-n LINES]
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"
lines=5; [[ "${1:-}" == "-n" ]] && lines="$2"
echo "run:     $RUN ($RUN_DIR)"
if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then echo "tmux:    $TMUX_SESSION (attach: tmux attach -t $TMUX_SESSION)"; else echo "tmux:    no session"; fi
pids=$(run_pids)
if [[ -n "$pids" ]]; then echo "process: running"; ps -o pid,etime,%cpu,rss,cmd -p "$(echo "$pids" | paste -sd,)" | cut -c1-160; else echo "process: not running"; fi
[[ -f "$RUN_DIR/STOP" ]] && echo "note:    stop requested"
py() { if [[ -x "$MAX_VENV/bin/python" ]]; then "$MAX_VENV/bin/python" "$@"; else python3 "$@"; fi; }
if [[ -f "$RUN_DIR/status.json" ]]; then
  echo "--- status.json"
  py - "$RUN_DIR/status.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
best = s.pop('best', None)
print('  ' + '  '.join(f'{k}={v}' for k, v in s.items()))
if best:
    print(f"  best: step {best.get('step')} mean AbsRel {best.get('score'):.4f} " +
          ' '.join(f"{k}:AbsRel={v['abs_rel']:.4f},d1={v['d1']:.3f}" for k, v in best.items() if isinstance(v, dict)))
EOF
fi
[[ -f "$RUN_DIR/logs/metrics.jsonl" ]] && { echo "--- latest losses"; tail -n "$lines" "$RUN_DIR/logs/metrics.jsonl"; }
[[ -f "$RUN_DIR/logs/validation.jsonl" ]] && { echo "--- latest validation"; tail -n 2 "$RUN_DIR/logs/validation.jsonl"; }
[[ -e "$RUN_DIR/logs/current.log" ]] && { echo "--- log tail ($RUN_DIR/logs/current.log)"; tail -n "$lines" "$RUN_DIR/logs/current.log"; }
[[ -d "$RUN_DIR/checkpoints" ]] && { echo "--- checkpoints"; ls -lh --time-style=+'%F %T' "$RUN_DIR/checkpoints" | tail -n +2; }
if command -v nvidia-smi >/dev/null; then
  echo "--- GPUs"
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/  process /'
fi
