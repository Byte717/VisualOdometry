#!/bin/bash
#SBATCH -J x34diag
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=40G
#SBATCH -t 00:10:00
#SBATCH -w ilab3
#SBATCH -o /common/users/%u/vo/slurm/x34diag_%j.out.txt
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
. $VO/env/bin/activate; cd $VO/code/x34
python diag_recipe.py sample.json $VO/x34_runs/main1 $VO/x34_runs/diag1; echo "EXIT $?"
