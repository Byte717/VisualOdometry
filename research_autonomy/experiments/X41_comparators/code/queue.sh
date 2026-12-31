#!/bin/bash
# X41 desktop queue (RULES.md section 5): models one after another on this lab desktop, through nextgen/evaluate.py of $VO/code/ra_y6 (commit 191fba2f).
# usage: bash queue.sh <model>[:<cams>[:<photo list>[:<out dir>]]] ...      defaults: cams U,K,X; list $VO/code/x22/list.json; out $VO/results/x41
# Before each model: stops (exit 3) if a user is logged in or the GPU is busy. Run it in the foreground of one ssh session (keep-alive), one per desktop.
export VO=/common/users/$USER/vo; R=$VO/code/ra_y6; W=/common/users/$USER/x41_tmp; mkdir -p $W/tmp
export TMPDIR=$W/tmp HF_HOME=$VO/weights/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 PYTHONUNBUFFERED=1
. $VO/env/bin/activate; cd $R || exit 2
echo "HOST $(hostname) $(date -Is) GPU $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) code $(sha256sum nextgen/evaluate.py models.py | cut -c1-12 | tr '\n' ' ')"
for job in "$@"; do
  IFS=: read -r m cams list out <<< "$job"; cams=${cams:-U,K,X}; list=${list:-$VO/code/x22/list.json}; out=${out:-$VO/results/x41}; mkdir -p $out
  u=$(who | wc -l); IFS=', ' read -r util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)"
  if [ "$u" -gt 0 ] || [ "$util" -gt 10 ] || [ "$mem" -gt 1000 ]; then echo "STOP before $m: $u users logged in, GPU $util% $mem MiB on $(hostname) $(date -Is)"; exit 3; fi
  echo "== $m cams $cams list $(basename $list) out $out start $(date -Is)"; t=$(date +%s)
  nice -n 10 python nextgen/evaluate.py $m bench:$list $out --frames=W --cams=$cams --level=top; c=$?
  echo "== $m exit $c seconds $(( $(date +%s) - t )) end $(date -Is)"
  [ $c -ne 0 ] && exit $c
done
echo "QUEUE DONE $(hostname) $(date -Is)"
