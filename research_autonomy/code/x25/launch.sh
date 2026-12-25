#!/bin/bash
# X25: the one run. usage: bash launch.sh <list.json> <machine>      five models in two halves, in four lanes, so that at most 4 GPUs run at once. The time limits add up to 3.83 GPU hours, 3.91 with the timing jobs. Runs on the cluster.
[ -n "$2" ] || { echo "which machine?"; exit 1; }; cd /common/users/$USER/vo; mkdir -p results/x25; lane=(); i=0
for h in 0 1; do
  for m in moge2 metricanything_pointmap foundationgeo unik3d unidepth_v2; do
    t=00:25:00; [[ $m == uni* ]] && t=00:20:00; l=$((i % 4)); d=; [ -n "${lane[$l]}" ] && d="-d afterany:${lane[$l]}"
    lane[$l]=$(${SBATCH:-sbatch} --parsable -w $2 -J x25_${m}_$h -t $t $d code/ra/gpu.sbatch python ../x25/run.py $m $PWD/code/x25/$1 $PWD/results/x25 20 $h 2); echo "lane $l $m half $h limit $t ${d:-first} -> ${lane[$l]}"; i=$((i+1))
  done
done
