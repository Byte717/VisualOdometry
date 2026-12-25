#!/bin/bash
#SBATCH -J x32b_diag
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=48G
#SBATCH -t 00:03:00
#SBATCH -o /common/users/%u/vo/slurm/x32b_diag_%j.out.txt
JOB_T0=$(date +%s)
# X32b addendum, F-only diagnosis (../RULES.md section 6): one GPU, Slurm limit 3 min (the lead's cap), program hard stop 168 s from the job start.
# usage (from code/x32b on the cluster, where diag.py sits next to X32b's frozen code): sbatch -w ilab3 diag.sbatch <out dir>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x32b
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum -c --strict diag_frozen.sha256 || { echo 'STOP: code is not the frozen code'; exit 3; }
python diag.py sample.json "$1" --hard-stop-sec 168 --job-start $JOB_T0
echo "EXIT $? $(date -Is)"
