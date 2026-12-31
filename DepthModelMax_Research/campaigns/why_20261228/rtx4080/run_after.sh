#!/bin/sh
# On the GPU machine, from the study folder: wait for the queue whose process id is $1, run the diagnosis jobs from the
# separate code copy in try_next/, then let the paused study continue.
#   nohup setsid sh DepthModelMax_Research/campaigns/why_20261228/rtx4080/run_after.sh PID > /dev/null 2>&1 &
D=$(cd "$(dirname "$0")/../../../.." && pwd)
N=$D/DepthModelMax_Research/campaigns/why_20261228/rtx4080
mkdir -p "$N/logs"
echo $$ > "$N/logs/pid"
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 60; done
cd "$D/try_next" || exit 1
# The copy reads the photos and the NYU scene list through links into the study folder.
mkdir -p DepthModelMax_Research/campaigns
[ -e DepthModelMax_Research/.scratch ] || ln -s "$D/DepthModelMax_Research/.scratch" DepthModelMax_Research/.scratch
[ -e DepthModelMax_Research/campaigns/jepa_mac_20261227 ] || \
    ln -s "$D/DepthModelMax_Research/campaigns/jepa_mac_20261227" DepthModelMax_Research/campaigns/jepa_mac_20261227
PYTHONPATH="$D/try_next:$D/DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps" PYTHONDONTWRITEBYTECODE=1 \
    PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MATCH_CAMPAIGN="$N" \
    "$D/.venv/bin/python" -u -m research_reset.match.queue "$N/manifests/jobs.json" >> "$N/logs/queue.log" 2>&1
for p in $(ps -eo pid=,stat=,args= | awk '$2 ~ /^T/ && /research_reset\.match/ {print $1}'); do kill -CONT "$p"; done
echo "diagnosis runs over; paused study processes continued" >> "$N/logs/queue.log"
