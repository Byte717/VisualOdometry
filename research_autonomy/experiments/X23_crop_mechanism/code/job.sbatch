#!/bin/bash
#SBATCH -J x23
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=40G
#SBATCH -t 00:09:00
#SBATCH -o /common/users/%u/vo/slurm/x23_%j.log
# X23 step 1 (RULES.md section 2 and 7): one GPU, Slurm limit 9 minutes = 0.15 GPU hours, program hard stop 240 s of network passes.
# usage (from code/x23 on the cluster): sbatch -w ilab3 job.sbatch <out dir>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x23
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python x23_run.py $VO/code/x17/kitti40.json "$1" --kitti $VO/data/moge_eval/KITTI --x17 $VO/results/x17/records.jsonl --hard-stop 240
echo "EXIT $? $(date -Is)"
