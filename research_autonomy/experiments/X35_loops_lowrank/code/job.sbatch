#!/bin/bash
#SBATCH -J x35
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=48G
#SBATCH -t 01:26:00
#SBATCH -o /common/users/%u/vo/slurm/x35_%j.out.txt
# X35 main run (RULES.md sections 3 and 8): one GPU, Slurm limit 86 minutes, program hard stop 82 minutes.
# usage (from code/x35 on the cluster): sbatch -w ilab3 job.sbatch <out dir> <steps>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x35
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum x35.py x32.py analyze.py sample.json
sha256sum -c --strict frozen.sha256 || { echo 'STOP: code is not the frozen code'; exit 3; }
python x35.py sample.json "$1" --steps "$2" --hard-stop-min 82 --x32-fisher $VO/results/x32/run1/fisher.json
echo "EXIT $? $(date -Is)"
python analyze.py "$1/records.jsonl" "$1/marks.json" --plan "$1/plan.json" > "$1/analyze.out.txt" 2>&1; echo "ANALYZE EXIT $?"
