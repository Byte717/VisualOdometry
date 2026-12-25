#!/bin/bash
#SBATCH -J x35p
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=32G
#SBATCH -t 00:12:00
#SBATCH -o /common/users/%u/vo/slurm/x35p_%j.out.txt
# X35 probe (RULES.md section 3): gates and timings only; prints no loss and no metric.
# usage (from code/x35 on the cluster): sbatch -w ilab3 probe.sbatch <out dir>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x35
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum x35.py x32.py sample.json
python x35.py sample.json "$1" --probe --x32-fisher $VO/results/x32/run1/fisher.json
echo "EXIT $? $(date -Is)"
