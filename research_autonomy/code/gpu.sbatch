#!/bin/bash
#SBATCH -p unlimited
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -o /common/users/%u/vo/slurm/%x_%j.log
# usage: sbatch -J name gpu.sbatch <command...>   runs inside the campaign environment
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 PYTHONUNBUFFERED=1
mkdir -p $TMPDIR; . $VO/env/bin/activate; cd $VO/code/ra
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is) CMD $*"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$@"; c=$?; echo "EXIT $c $(date -Is)"; exit $c
