#!/bin/bash
# X25 on one idle lab desktop outside Slurm (allowed by the owner for idle machines). usage: bash desk.sh <model> <half 0|1> <list.json> <minutes at most>
# Starts only if nobody is logged in and the card is idle; runs under nice; gives way (exit 75) within 20 seconds if somebody logs in or another program uses the card. The run can be continued afterwards.
export VO=/common/users/$USER/vo TMPDIR=/tmp/x25_$USER HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 PYTHONUNBUFFERED=1
m=$1; h=$2; host=$(hostname -s); log=$VO/slurm/x25_${m}_${h}_desk-$host.log
people() { who | awk -v u=$USER '$1 != u' | wc -l; }
others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read p; do [ "$(ps -o user= -p $p 2>/dev/null)" = "$(id -un)" ] || echo $p; done | wc -l; }
use=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1); [ "$(people)" = 0 ] && [ "$(others)" = 0 ] && [ "${use%%,*}" -lt 10 ] && [ "${use##*, }" -lt 600 ] || { echo "NOT IDLE $host: people $(people), others on the card $(others), use $use"; exit 74; }
mkdir -p $TMPDIR; . $VO/env/bin/activate; cd $VO/code/ra; s=$(date +%s)
echo "HOST $host DESKTOP $(date -Is) CMD $m half $h; $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)" | tee -a $log
nice -n 10 timeout ${4}m python ../x25/run.py $m $VO/code/x25/$3 $VO/results/x25 20 $h 2 >> $log 2>&1 & p=$!
gave=0; while kill -0 $p 2>/dev/null; do sleep 10; if [ "$(people)" != 0 ] || [ "$(others)" != 0 ]; then gave=1; kill -TERM $p; break; fi; done
wait $p; c=$?; [ $gave = 1 ] && c=75
echo "EXIT $c $(date -Is) seconds $(( $(date +%s)-s ))" | tee -a $log; grep "DONE\|Error" $log | tail -2; exit $c
