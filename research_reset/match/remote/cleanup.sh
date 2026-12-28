#!/bin/sh
# On the Mac, when the jobs are done: fetch the results and final weights, check them byte for byte, then delete the
# folder send.sh made there.  Nothing else on that machine is touched.  Run learning curves and extra measures on that
# machine first: the in-between snapshots are not fetched.
#   sh research_reset/match/remote/cleanup.sh user@host [folder-there]
set -e
host=$1; dest=${2:-visualodometry}
rsh="ssh -p ${PORT:-22}"      # PORT=2222 sh ... for a machine whose SSH listens elsewhere
[ -n "$host" ] || { echo "usage: sh $0 user@host [folder-there]"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
cd "$(git -C "$here" rev-parse --show-toplevel)"
BOTH="DepthModelMax_Research/campaigns/recurrent_depth_20261228/rtx4080 DepthModelMax_Research/campaigns/depthpro75_20261227/rtx4080"
S=DepthModelMax_Research/.scratch/depthpro75_20261227
$rsh "$host" "[ -f '$dest/.made_by_depth_study' ]" || { echo "$dest is not a folder we made: nothing deleted"; exit 1; }
for N in $BOTH; do
    $rsh "$host" "p=\$(cat '$dest/$N/logs/pid' 2>/dev/null); [ -z \"\$p\" ] || ! kill -0 \$p 2>/dev/null" \
        || { echo "jobs are still running: nothing deleted"; exit 1; }
done
sh "$here/get.sh" "$host" "$dest"
mkdir -p "$S/runs_rtx4080"
rsync -e "$rsh" -a --include='*/' --include='last.pt' --include='encoder.pt' --exclude='*' "$host:$dest/$S/runs/" "$S/runs_rtx4080/"
for N in $BOTH; do
    $rsh "$host" "[ -d '$dest/$N' ]" || continue
    $rsh "$host" "cd '$dest/$N' && find . -type f -exec sha256sum {} +" | (cd "$N" && shasum -a 256 -c - > /dev/null)
done
$rsh "$host" "cd '$dest/$S/runs' && find . \( -name last.pt -o -name encoder.pt \) -exec sha256sum {} +" \
    | (cd "$S/runs_rtx4080" && shasum -a 256 -c - > /dev/null)
$rsh "$host" "rm -rf -- '$dest'"
echo "results and weights are on this Mac and checked; $dest on $host is deleted"
