#!/bin/bash
#SBATCH -p unlimited
#SBATCH -n 1
#SBATCH -G 1
#SBATCH -w ilab3
#SBATCH -t 03:00:00
#SBATCH -o /common/users/%u/vo/slurm/%x_%j.log
# X38 P2 evaluation (research_autonomy/experiments/X38_nextgen/P2_RULES.md section 5): one model on the frozen dev manifest's ranking tier,
# frame W (whole photo), cameras $CAMS (default U,K; K where the set has intrinsics), level top, through evaluate.py of the deployed P2
# code copy. CAMS=U: moge2 (P2_RULES.md v3 section 5).
# Resumable: rerunning the same command continues where it stopped (evaluate.py counts a photo once all its lines are written).
# usage: sbatch -J x38_p2e_<name> p2_eval.sbatch '<spec>' <name> [evaluate.py options: --key=ema | --key=model | --part=0/20]
#   <spec> may name $MOGE2_VITB or $NG (expanded here, on the node), e.g. 'student:$MOGE2_VITB' or 'student:$NG/runs/p2b_s0/checkpoints/00002000.pt'
set -u
export VO=/common/users/$USER/vo HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export NG=${NG:-/freespace/local/$USER/ng} NG_THIRD_PARTY=${NG_THIRD_PARTY:-$VO/code/third_party}
export MOGE2_VITB=$(ls -1 $VO/weights/hf/hub/models--microsoft--moge-2-vitb-normal/snapshots/*/model.pt | head -1)
CODE=${CODE:-$VO/code/ra_p2} OUT=${OUT:-$VO/results/x38_p2} DEVM=${DEVM:-$VO/ng_dev/manifest.json} CAMS=${CAMS:-U,K}
SPEC=${1:-}; NAME=${2:-}
[ -n "$SPEC" ] && [ -n "$NAME" ] || { echo "usage: sbatch p2_eval.sbatch '<spec>' <name> [evaluate.py options]"; exit 2; }
shift 2
SPEC=$(eval echo "$SPEC")
echo "HOST $(hostname -s) JOB ${SLURM_JOB_ID:-none} $(date -Is) SPEC $SPEC NAME $NAME OUT $OUT CAMS $CAMS ARGS $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "0c64d07b9aaae55a197d1da6afb9d0b8e7d2eb706c6b2bc4fd8863798c4c2174  $DEVM" | sha256sum -c - || { echo "dev manifest is not the frozen one"; exit 3; }
case $SPEC in student:*) [ -f "${SPEC#student:}" ] || { echo "no file ${SPEC#student:}"; exit 2; }; sha256sum "${SPEC#student:}" ;; esac    # vitb_init: 16b8110e...
. $VO/env/bin/activate
cd $CODE/nextgen || exit 2
cat $CODE/DEPLOYED*.txt 2>/dev/null
sha256sum evaluate.py judge.py ../models.py | cut -c1-16
mkdir -p $OUT
python evaluate.py "$SPEC" dev:$DEVM:rank $OUT --frames=W --cams=$CAMS --name=$NAME "$@"
c=$?
echo "EXIT $c $(date -Is)"
exit $c
