#!/bin/sh
# On the GPU machine, from the study folder (brief D): wait for the process $1 (the tilted-lens data fetch), check that the rooms lists
# are complete, then run the jobs of manifests/jobs.json from the separate code copy in try_next/.  The list may grow while this runs.
# Unlike run_after.sh it never continues the paused study.  A failed check stops here and stays visible in logs/queue.log.
#   nohup setsid sh DepthModelMax_Research/campaigns/overnight_20261229/rtx4080/run_d.sh PID > /dev/null 2>&1 &
D=$(cd "$(dirname "$0")/../../../.." && pwd)
N=$D/DepthModelMax_Research/campaigns/overnight_20261229/rtx4080
mkdir -p "$N/logs"
echo $$ > "$N/logs/pid_d"
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 30; done
cd "$D/try_next" || exit 1
export PYTHONPATH="$D/try_next:$D/DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps" PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MATCH_CAMPAIGN="$N"
if ! "$D/.venv/bin/python" -u -m research_reset.match.remote.verify_rooms >> "$N/logs/queue.log" 2>&1; then
    echo "brief D queue NOT started: the rooms check failed (see above)" >> "$N/logs/queue.log"
    exit 1
fi
"$D/.venv/bin/python" -u -m research_reset.match.remote.nightqueue "$N/manifests/jobs.json" >> "$N/logs/queue.log" 2>&1
echo "brief D queue ended" >> "$N/logs/queue.log"
