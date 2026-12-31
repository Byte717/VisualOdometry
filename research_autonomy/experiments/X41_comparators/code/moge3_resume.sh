#!/bin/bash
# X41 lead amendment 2 (RULES.md section 8): resume MoGe-3 ONCE from its own records after an infrastructure interruption, same command, list, folder and cameras.
# Budget: timeout = 12,600 s minus the first segment's wall time (argument). The 300-photo decision of section 7 stands and is not taken again.
# usage: bash moge3_resume.sh <seconds used by the first segment>      exit 2: refused (resumed already / no budget / no records); 3: desktop not idle; 124: timeout
export VO=/common/users/$USER/vo; R=$VO/code/ra_y6; W=/common/users/$USER/x41_tmp; mkdir -p $W/tmp
export TMPDIR=$W/tmp HF_HOME=$VO/weights/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 PYTHONUNBUFFERED=1
. $VO/env/bin/activate; cd $R || exit 2
OUT=$VO/results/x41_moge3; LIST=$VO/code/x22/list.json; F=$OUT/moge3_0.jsonl; MARK=$OUT/RESUMED_ONCE; CAP=12600; used=$1
[ -n "$used" ] && [ "$used" -gt 0 ] || { echo "STOP: give the first segment's seconds"; exit 2; }
[ -e "$MARK" ] && { echo "STOP: resumed once already: $(cat $MARK)"; exit 2; }
[ -s "$F" ] || { echo "STOP: no records in $F"; exit 2; }
left=$(( CAP - used )); [ $left -gt 300 ] || { echo "STOP: $left s left of the cap"; exit 2; }
echo "HOST $(hostname) $(date -Is) GPU $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) code $(sha256sum nextgen/evaluate.py models.py | cut -c1-12 | tr '\n' ' ')"
u=$(who | wc -l); IFS=', ' read -r util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)"
if [ "$u" -gt 0 ] || [ "$util" -gt 10 ] || [ "$mem" -gt 1000 ]; then echo "STOP before the resume: $u users logged in, GPU $util% $mem MiB on $(hostname) $(date -Is)"; exit 3; fi
n0=$(grep -c '"last": true' $F); echo "$(hostname) $(date -Is) first segment $used s, timeout $left s, photos done before $n0" > $MARK
t0=$(date +%s); echo "== moge3 RESUME cams U,K list $(basename $LIST) out $OUT start $(date -Is), $n0 photos done, timeout $left s"
timeout $left nice -n 10 python nextgen/evaluate.py moge3 bench:$LIST $OUT --frames=W --cams=U,K --level=top; c=$?
echo "== moge3 RESUME exit $c seconds $(( $(date +%s) - t0 )) photos $(grep -c '"last": true' $F) end $(date -Is)"; exit $c
