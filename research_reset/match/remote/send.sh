#!/bin/sh
# On the Mac: copy the code, training data and starting weights to the NVIDIA machine (about 5 GB the first time).
# Safe to repeat; only what changed is sent.  Sign-in is by SSH key.
#   sh research_reset/match/remote/send.sh user@host [folder-there]
set -e
host=$1; dest=${2:-visualodometry}
rsh="ssh -p ${PORT:-22}"      # PORT=2222 sh ... for a machine whose SSH listens elsewhere
[ -n "$host" ] || { echo "usage: sh $0 user@host [folder-there]"; exit 2; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
S=DepthModelMax_Research/.scratch/depthpro75_20261227
folders="$S/arkit_vga/frames $S/hypersim_vga/frames $S/bench $S/weights DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps"
# Everything goes into one new folder, marked as ours; cleanup.sh deletes only a folder that carries the mark.
$rsh "$host" "if [ -e '$dest' ] && [ ! -f '$dest/.made_by_depth_study' ]; then echo '$dest already exists there and is not ours: name a new folder'; exit 1; fi
    mkdir -p '$dest' && : > '$dest/.made_by_depth_study' && for f in $folders; do mkdir -p '$dest'/\$f; done"
# code and the study's records: exactly the files git tracks
git ls-files -z research_reset DepthModelMax_Research/campaigns/recurrent_depth_20261228 \
        DepthModelMax_Research/campaigns/jepa_mac_20261227/manifests/nyu_scenes.json \
        DepthModelMax_Research/campaigns/depthpro75_20261227/rtx4080 \
    | tar -czf - --null -T - | $rsh "$host" "tar -xzf - -C '$dest'"
for f in $S/arkit_vga/frames $S/hypersim_vga/frames DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps $S/bench; do
    echo "sending $f"; rsync -e "$rsh" -a --partial "$f/" "$host:$dest/$f/"
done
for f in $S/arkit_vga/frames.jsonl $S/hypersim_vga/frames.jsonl $S/weights/dinov2_vits14_pretrain.pth; do
    echo "sending $f"; rsync -e "$rsh" -a --partial "$f" "$host:$dest/$f"
done
echo "done.  On that machine:  cd $dest && sh research_reset/match/remote/run.sh PYTHON"
