#!/bin/bash
#SBATCH -J x34b
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=48G
#SBATCH -t 01:05:00
#SBATCH -o /common/users/%u/vo/slurm/x34b_%j.out.txt
# X34b (RULES.md sections 5-6): one GPU; Slurm limit 65 min, program hard stop 60 min (lead's cap 1.3 GPU h).
# usage (from $VO/code/x34b): smoke: sbatch -t 00:06:00 job_b.sbatch <out dir> --smoke (never analysed) ; main: sbatch job_b.sbatch <out dir>
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p $TMPDIR "$1"; . $VO/env/bin/activate; cd $VO/code/x34b
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sha256sum x34b.py analyze_b.py x34_copy.py x32_copy.py sample_b.json wf_mask.npz x22_ref.json x34_wf_ref.json sample.json corp_files.sha256
(cd $VO/code/third_party/corp_c3f2a57 && find LICENSE pruning config -type f | xargs sha256sum | LC_ALL=C sort -k2 | sha256sum)
python x34b.py sample_b.json wf_mask.npz x22_ref.json x34_wf_ref.json sample.json "$1" --hard-stop-min 60 "${@:2}"
echo "EXIT $? $(date -Is)"
case " $* " in *" --smoke "*) echo "smoke: no analysis";; *) python analyze_b.py "$1" sample_b.json "$1/verdict.json" > "$1/analyze.out.txt" 2>&1; echo "ANALYZE EXIT $?";; esac
