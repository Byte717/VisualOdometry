#!/bin/sh
# On the Mac: fetch the results, events and logs (not the weights).
#   sh research_reset/match/remote/get.sh user@host [folder-there]
set -e
host=$1; dest=${2:-visualodometry}
rsh="ssh -p ${PORT:-22}"      # PORT=2222 sh ... for a machine whose SSH listens elsewhere
[ -n "$host" ] || { echo "usage: sh $0 user@host [folder-there]"; exit 2; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
BOTH="DepthModelMax_Research/campaigns/recurrent_depth_20261228/rtx4080 DepthModelMax_Research/campaigns/depthpro75_20261227/rtx4080"
for N in $BOTH; do
    $rsh "$host" "[ -d '$dest/$N' ]" || continue
    mkdir -p "$N"
    rsync -e "$rsh" -a "$host:$dest/$N/" "$N/"
done
