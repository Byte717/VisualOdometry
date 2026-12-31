#!/bin/bash
# NEXTGEN acquisition job (X38/X39). Runs OUTSIDE Slurm on ONE iLab host: downloads are network work with light CPU, and Slurm is for GPU jobs.
# $NG is node-local (/freespace/local/$USER/ng), so the labeler's GPU jobs must run on the same host (sbatch -w HOST).
#
# Start it detached, with keep-job IN THE SAME CALL (background programs die when the last login closes; non-Slurm processes die after
# 24 CPU-hours; acquire.py stops itself at --cpu-budget-h 20 and a rerun resumes):
#   ilab run ilab3 'keep-job 72; cd /common/users/$USER/vo/code/ra/nextgen && nohup bash acquire_job.sh openimages --n 100000 --seed 0 >/dev/null 2>&1 &'
# Monitor:
#   ilab run ilab3 'tail -n 4 /freespace/local/$USER/ng/logs/STATUS; tail -n 2 $(ls -t /freespace/local/$USER/ng/logs/*.log | head -1)'
# Chain: <source step> -> dedupe (exposed sets only) -> shard. Any non-zero exit stops the chain and stays visible in STATUS
# (3 = CPU budget reached, 4 = candidates exhausted: rerun the same command, with a larger --oversample for 4).
set -u
export VO=/common/users/$USER/vo
export NG=${NG:-/freespace/local/$USER/ng}
export TMPDIR=$NG/tmp OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
EVAL_LISTS=${EVAL_LISTS:-"$VO/data/moge_eval $VO/data/g1"}          # EXPOSED sets only; fresh sets are refused by acquire.py
COPY=${COPY:-/common/users/$USER/ng/manifests}
mkdir -p "$NG/logs" "$TMPDIR"
if command -v keep-job >/dev/null 2>&1; then keep-job "${KEEP_HOURS:-72}"; else echo "$(date -Is) WARNING keep-job not found" >> "$NG/logs/STATUS"; fi
. "$VO/env/bin/activate"
cd "$(dirname "$0")" || exit 1

run() {
  local name=$1; shift
  local log=$NG/logs/${name}_$(date +%Y%m%d_%H%M%S).log
  echo "$(date -Is) START $name host=$(hostname) args: $*" >> "$NG/logs/STATUS"
  nice -n 10 python acquire.py --root "$NG" "$@" > "$log" 2>&1
  local c=$?
  echo "$(date -Is) EXIT $c $name log=$log" >> "$NG/logs/STATUS"
  return $c
}

case "${1:-}" in
  openimages|yfcc|commons)
    run "$1" "$@" && run dedupe dedupe --eval-lists $EVAL_LISTS && run shard shard --manifest-copy "$COPY" ${PRUNE:+--prune-stage} ;;
  fetch-meta|dedupe|shard)
    run "$1" "$@" ;;
  *)
    echo "usage: bash acquire_job.sh {openimages|yfcc|commons|fetch-meta|dedupe|shard} [acquire.py arguments]"; exit 2 ;;
esac
