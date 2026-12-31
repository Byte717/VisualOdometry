#!/bin/bash
# X41 lead amendment (RULES.md section 7): MoGe-3 on all X22 photos, cameras U and K, fp32, through nextgen/evaluate.py of $VO/code/ra_y6 (commit 191fba2f).
# Hard cap 12,600 s wall (loading included); stop when the projection after 300 photos exceeds it. Run in the foreground of one ssh session (keep-alive), on an idle desktop.
# usage: bash moge3_job.sh            exit 3: desktop not idle; 4: stopped by the projection rule; 124: hard timeout; else evaluate.py's exit
export VO=/common/users/$USER/vo; R=$VO/code/ra_y6; W=/common/users/$USER/x41_tmp; mkdir -p $W/tmp
export TMPDIR=$W/tmp HF_HOME=$VO/weights/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 PYTHONUNBUFFERED=1
. $VO/env/bin/activate; cd $R || exit 2
OUT=$VO/results/x41_moge3; LIST=$VO/code/x22/list.json; CAP=12600; N=3554; F=$OUT/moge3_0.jsonl; mkdir -p $OUT
echo "HOST $(hostname) $(date -Is) GPU $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) code $(sha256sum nextgen/evaluate.py models.py | cut -c1-12 | tr '\n' ' ')"
u=$(who | wc -l); IFS=', ' read -r util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)"
if [ "$u" -gt 0 ] || [ "$util" -gt 10 ] || [ "$mem" -gt 1000 ]; then echo "STOP before moge3: $u users logged in, GPU $util% $mem MiB on $(hostname) $(date -Is)"; exit 3; fi
[ -s "$F" ] && { echo "STOP: $F exists already; the projection rule needs a fresh run"; exit 2; }
t0=$(date +%s); echo "== moge3 cams U,K list $(basename $LIST) out $OUT start $(date -Is) cap $CAP s"
timeout $CAP nice -n 10 python nextgen/evaluate.py moge3 bench:$LIST $OUT --frames=W --cams=U,K --level=top &
pid=$!; t1=; t179=; decided=0
while kill -0 $pid 2>/dev/null; do
  sleep 10; n=$(grep -c '"last": true' $F 2>/dev/null); n=${n:-0}; now=$(date +%s)
  [ $(( (now - t0) % 60 )) -lt 10 ] && echo "WATCH $(( now - t0 )) s, $n photos"
  [ -z "$t1" ] && [ "$n" -ge 1 ] && t1=$now
  [ -z "$t179" ] && [ "$n" -ge 179 ] && t179=$now && echo "WATCH t(1) $(( t1 - t0 )) s, t(179) $(( t179 - t0 )) s"
  if [ $decided -eq 0 ] && [ "$n" -ge 300 ]; then
    decided=1; proj=$(( now - t0 + 105 * (t179 - t1) * (N - n) / (100 * 178) ))
    echo "PROJECTION at $n photos, $(( now - t0 )) s: r = $(( (t179 - t1) * 1000 / 178 )) ms/photo, projected total $proj s (cap $CAP s)"
    if [ $proj -gt $CAP ]; then echo "STOP: projected above the cap -> partial, not in the table $(date -Is)"; kill $pid; wait $pid; echo "== moge3 exit 4 seconds $(( $(date +%s) - t0 )) end $(date -Is)"; exit 4; fi
  fi
done
wait $pid; c=$?; echo "== moge3 exit $c seconds $(( $(date +%s) - t0 )) photos $(grep -c '"last": true' $F) end $(date -Is)"; exit $c
