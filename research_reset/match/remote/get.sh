#!/bin/sh
# On the Mac: fetch the results, events and logs (not the weights).
#   sh research_reset/match/remote/get.sh user@host [folder-there]
set -e
host=$1; dest=${2:-visualodometry}
[ -n "$host" ] || { echo "usage: sh $0 user@host [folder-there]"; exit 2; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
N=DepthModelMax_Research/campaigns/recurrent_depth_20261228/rtx4080
mkdir -p "$N"
rsync -a "$host:$dest/$N/" "$N/"
