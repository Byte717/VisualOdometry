#!/bin/bash
#SBATCH -J x24
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=40G
#SBATCH -t 00:17:00
#SBATCH -o /common/users/%u/vo/slurm/x24_%j.log
# X24 step B: five models in turn, one process each (their packages clash). Hard limit 17 minutes = 0.28 GPU hours (RULES.md).
# usage (from code/x24 on the cluster): sbatch -w ilab3 job.sbatch <cache dir> <new records dir> <seconds of the -t limit, 1020>
# A repeat: a NEW records dir, a shorter -t, and that -t in seconds as the third argument.
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
[ -e "$2" ] && { echo "records folder $2 exists: a repeat needs a new one"; exit 1; }
mkdir -p $TMPDIR "$2"; . $VO/env/bin/activate; cd $VO/code/x24
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
T0=$(date +%s); i=0; STEP=$(( (${3:-1020} - 30) / 5 ))      # model i starts no map after T0 + i x STEP
for m in moge2 metricanything_pointmap foundationgeo unik3d unidepth_v2; do
  i=$((i+1)); python run.py $m "$1" "$2/x24_$m.jsonl" --deadline $((T0 + i*STEP)); echo "MODEL $m EXIT $? $(date -Is)"
done
echo "JOB_DONE $(date -Is)"
