#!/bin/sh
# On the NVIDIA machine: what is running, how far it is, and anything that failed.
cd "$(dirname "$0")/../../.." || exit 1
PATH="$PATH:/usr/lib/wsl/lib"      # where WSL keeps nvidia-smi; an SSH command does not get it by itself
N=${1:-DepthModelMax_Research/campaigns/recurrent_depth_20261228/rtx4080}      # or the level field's rtx4080 folder
if kill -0 "$(cat "$N/logs/pid" 2>/dev/null)" 2>/dev/null; then echo "RUNNING"; else echo "NOT RUNNING"; fi
run=$(grep '"job_start"' "$N/events.jsonl" 2>/dev/null | tail -n 1 | sed 's/.*"run": "\([^"]*\)".*/\1/')
if [ -n "$run" ]; then
    echo "job: $run  ($(grep '"job_end"' "$N/events.jsonl" | grep -c '"exit": 0') finished)"
    tail -n 1 "$N/experiments/$run/train.jsonl" 2>/dev/null | cut -c1-200
else
    echo "no job yet; checks:"
fi
grep '"job_end"' "$N/events.jsonl" 2>/dev/null | grep -v '"exit": 0' | sed 's/^/FAILED: /'
grep -hE "Traceback|Error|^CHECK FAILED" "$N"/logs/*.log 2>/dev/null | tail -n 5
tail -n 6 "$N/logs/queue.log" 2>/dev/null | cut -c1-200
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
