#!/bin/bash
#SBATCH -J x33
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=40G
#SBATCH -t 00:30:00
#SBATCH -o /common/users/%u/vo/slurm/x33_%j.out.txt
# X33 run (RULES.md section 8): one GPU, Slurm limit 30 minutes = 0.5 GPU hours, program hard stop 26 minutes, then a first analysis on CPU
# (the verdict of record is analyze.py rerun on the Mac with X32's fisher.json).
# usage (from code/x33 on the cluster): sbatch -w ilab3 job.sbatch <out dir>            (30 min, hard stop 26)
#        only with the lead's yes:       sbatch -w ilab3 -t 00:45:00 job.sbatch <out dir> 41   (45 min, hard stop 41)
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x33
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum x33.py analyze.py sample.json sample_nyu.json
python x33.py sample.json sample_nyu.json "$1" --hard-stop-min ${2:-26}
echo "EXIT $? $(date -Is)"
python analyze.py "$1" "$1/verdict.json" > "$1/analyze.out.txt" 2>&1; echo "ANALYZE EXIT $? $(date -Is)"
