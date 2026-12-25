#!/bin/bash
#SBATCH -J x32b_smoke
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=48G
#SBATCH -t 00:12:00
#SBATCH -o /common/users/%u/vo/slurm/x32b_smoke_%j.out.txt
# X32b smoke run before the freeze (RULES.md section 7): gates and timings only; no held-out photo is loaded; no loss, probe value,
# gate outcome or metric is printed. usage (from code/x32b on the cluster): sbatch -w ilab3 smoke.sbatch <out dir>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x32b
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum x32b.py x32.py x35.py analyze.py sample.json
python x32b.py sample.json "$1" --x32-fisher $VO/results/x32/run1/fisher.json --smoke
echo "EXIT $? $(date -Is)"
