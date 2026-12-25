#!/bin/bash
#SBATCH -J x32b
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=48G
#SBATCH -t 01:09:00
#SBATCH -o /common/users/%u/vo/slurm/x32b_%j.out.txt
# X32b main run (RULES.md section 7): one GPU; Slurm limit and program hard stop as frozen there.
# usage (from code/x32b on the cluster): sbatch -w ilab3 job.sbatch <out dir>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x32b
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum -c --strict frozen.sha256 || { echo 'STOP: code is not the frozen code'; exit 3; }
python x32b.py sample.json "$1" --x32-fisher $VO/results/x32/run1/fisher.json --hard-stop-min 65
echo "EXIT $? $(date -Is)"
python analyze.py "$1/records.jsonl" "$1/plan.json" "$1/marks.json" > "$1/analyze.out.txt" 2>&1; echo "ANALYZE EXIT $?"
