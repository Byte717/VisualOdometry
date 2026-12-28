#!/bin/sh
# Waits for the level field's queue (its process id as $1), then runs this study's jobs one at a time.
#   nohup caffeinate -ims sh DepthModelMax_Research/campaigns/recurrent_depth_20261228/manifests/run_queue.sh PID \
#       >> DepthModelMax_Research/campaigns/recurrent_depth_20261228/logs/queue.log 2>&1 &
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
. /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONPATH="$PWD:$PWD/DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
export MATCH_CAMPAIGN=DepthModelMax_Research/campaigns/recurrent_depth_20261228
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 60; done; fi
python -u -m research_reset.match.queue "$MATCH_CAMPAIGN/manifests/jobs.json" &
queue=$!
sleep 10
python -u -m research_reset.match.snapshots >> "$MATCH_CAMPAIGN/logs/snapshots.log" 2>&1 &
wait $queue
