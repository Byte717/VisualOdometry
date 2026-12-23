#!/bin/bash
# usage: c2_make.sh i/n     shard i of n (from 0) of the virtual views of all families (c2_views.py). Restartable: finished shards are skipped. MetricScenes video (ms2) has no views.
T=/freespace/local/$USER/train
for k in ark av2 ca hs pi ta ms1; do
[ -f $T/c2v2/$k/index.${1/\//of}.jsonl ] || python c2_views.py make $T/src/$k $T/c1/$k $T/c2v2/$k $1 || exit 1
done
