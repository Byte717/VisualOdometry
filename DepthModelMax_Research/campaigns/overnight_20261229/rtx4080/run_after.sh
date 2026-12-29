#!/bin/sh
# On the GPU machine, from the study folder: wait for the process $1, run the overnight jobs from the separate code copy
# in try_next/, then let the paused study continue.  manifests/jobs.json may be edited while this runs.
#   nohup setsid sh DepthModelMax_Research/campaigns/overnight_20261229/rtx4080/run_after.sh PID > /dev/null 2>&1 &
D=$(cd "$(dirname "$0")/../../../.." && pwd)
N=$D/DepthModelMax_Research/campaigns/overnight_20261229/rtx4080
mkdir -p "$N/logs"
echo $$ > "$N/logs/pid"
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 30; done
cd "$D/try_next" || exit 1
PYTHONPATH="$D/try_next:$D/DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps" PYTHONDONTWRITEBYTECODE=1 \
    PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MATCH_CAMPAIGN="$N" \
    "$D/.venv/bin/python" -u -m research_reset.match.remote.nightqueue "$N/manifests/jobs.json" >> "$N/logs/queue.log" 2>&1
for p in $(ps -eo pid=,stat=,args= | awk '$2 ~ /^T/ && /research_reset\.match/ {print $1}'); do kill -CONT "$p"; done
echo "overnight runs over; paused study processes continued" >> "$N/logs/queue.log"
