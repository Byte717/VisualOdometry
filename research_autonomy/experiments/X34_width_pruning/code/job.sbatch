#!/bin/bash
#SBATCH -J x34
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=40G
#SBATCH -t 01:15:00
#SBATCH -w ilab3
#SBATCH -o /common/users/%u/vo/slurm/x34_%j.out.txt
# X34 (RULES.md sections 8-9): one GPU. Main run: Slurm limit 75 min, program hard stop 70 min.
# usage (from $VO/code/x34 on the cluster):
#   smoke (calibration photos only, no held-out photo read): sbatch -t 00:15:00 job.sbatch <out dir> --smoke
#   main:                                                    sbatch job.sbatch <out dir>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x34
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum x34.py x32_copy.py analyze.py x32_analyze_copy.py compare_x32.py sample.json
python x34.py sample.json "$1" --hard-stop-min 70 "${@:2}"
echo "EXIT $? $(date -Is)"
python analyze.py "$1" "$1/verdict.json" > "$1/analyze.out.txt" 2>&1; echo "ANALYZE EXIT $?"
