#!/bin/sh
# On the NVIDIA machine (Linux or WSL): one command that checks everything, then runs the study.  It detaches itself,
# so logging out does not stop it; the study starts only if the checks pass.
#   sh research_reset/match/remote/run.sh [python-that-has-torch-with-cuda] [campaign-folder]
cd "$(dirname "$0")/../../.." || exit 1
py=${1:-python3}
N=${2:-DepthModelMax_Research/campaigns/recurrent_depth_20261228/rtx4080}      # or the level field's rtx4080 folder
mkdir -p "$N/logs"
if [ -f "$N/logs/pid" ] && kill -0 "$(cat "$N/logs/pid")" 2>/dev/null; then
    echo "already running (see status.sh)"; exit 1
fi
export PYTHONPATH="$PWD:$PWD/DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MATCH_CAMPAIGN="$N"
nohup setsid sh -c 'echo $$ > "$2/logs/pid"
    "$1" -u -m research_reset.match.remote.preflight || exit 1
    "$1" -u -m research_reset.match.queue "$2/manifests/jobs.json" &
    queue=$!
    sleep 30
    "$1" -u -m research_reset.match.snapshots >> "$2/logs/snapshots.log" 2>&1 &
    wait $queue' run "$py" "$N" >> "$N/logs/queue.log" 2>&1 < /dev/null &
echo "started.  Follow with:  sh research_reset/match/remote/status.sh"
