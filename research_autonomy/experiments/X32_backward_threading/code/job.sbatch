#!/bin/bash
#SBATCH -J x32
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=40G
#SBATCH -t 00:50:00
#SBATCH -o /common/users/%u/vo/slurm/x32_%j.out.txt
# X32 main run (RULES.md sections 6-7): one GPU, Slurm limit 50 minutes = 0.83 GPU hours, program hard stop 45 minutes.
# usage (from code/x32 on the cluster): sbatch -w ilab3 job.sbatch <out dir>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x32
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum x32.py analyze.py sample.json
python x32.py sample.json "$1" --hard-stop-min 45
echo "EXIT $? $(date -Is)"
python analyze.py "$1/records.jsonl" "$1/verdict.json" > "$1/analyze.out.txt" 2>&1; echo "ANALYZE EXIT $?"
