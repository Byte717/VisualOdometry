#!/bin/bash
#SBATCH -J x34c
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=48G
#SBATCH -t 00:10:00
#SBATCH -o /common/users/%u/vo/slurm/x34c_%j.out.txt
JOB_T0=$(date +%s)
# X34c (RULES.md sections 5-6): one GPU; the hard stop counts from the job's start. The lead's cap is 1.0 GPU h for smokes and main run together.
# usage (from $VO/code/x34c): smoke: sbatch job_c.sbatch <out dir> --smoke   (never analysed)
#                             main:  sbatch -t <limit> job_c.sbatch <out dir> --hard-stop-min <minutes>   (limit and hard stop: RUN_LOG.md)
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x34c
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum -c --strict frozen.sha256 || { echo 'STOP: code or inputs are not the frozen ones'; exit 3; }
python x34c.py sample_b.json wf_mask.npz x34b_records.jsonl "$1" --job-start $JOB_T0 "${@:2}"
echo "EXIT $? $(date -Is)"
case " $* " in *" --smoke "*) echo "smoke: no analysis";; *) python analyze_c.py "$1" sample_b.json x34b_records.jsonl "$1/verdict.json" > "$1/analyze.out.txt" 2>&1; echo "ANALYZE EXIT $?";; esac
