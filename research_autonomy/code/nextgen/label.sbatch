#!/bin/bash
#SBATCH -p unlimited
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --array=0-3%4
#SBATCH -J ng_label
#SBATCH -o /common/users/%u/vo/slurm/%x_%A_%a.out.txt
# X38 teacher labels (NEXTGEN SHARD_FORMAT.md v1): one teacher, one camera mode, one block of image shards per array task, one GPU each.
# usage: sbatch -J ng_label_<teacher>_<cam> --array=0-<tasks-1>%4 -t <HH:MM:SS per task> [-w <host>] label.sbatch <teacher> <U|K> <shards per task> [<first shard>] [label.py options...]
#   task a labels image shards first+a*per .. first+(a+1)*per-1. Done shards are skipped, so the same command resumes; a task near its time limit stops between shards.
#   Keep %4: at most four GPUs at once. -t is the limit of each task. -w: $NG is node-local (/freespace/local), so run on the host that holds $NG/images.
#   depthpro2_h loads only with `export NG_ALLOW_DEPTHPRO2=1` before sbatch, and only after the owner's yes (PLAN.md §6.2).
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 PYTHONUNBUFFERED=1
export NG=${NG:-/freespace/local/$USER/ng}
mkdir -p $TMPDIR; . $VO/env/bin/activate; cd $VO/code/ra
echo "HOST $(hostname) JOB ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-none} $(date -Is) ARGS $*"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ $# -lt 3 ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then echo "usage: sbatch --array=0-N%4 label.sbatch <teacher> <U|K> <shards per task> [<first shard>] [label.py options...]"; echo "EXIT 2 $(date -Is)"; exit 2; fi
th=$(scontrol show job "$SLURM_ARRAY_JOB_ID" 2>/dev/null | grep -o 'ArrayTaskThrottle=[0-9]*' | head -1 | cut -d= -f2)
if [ -n "$th" ] && [ "$th" -gt 4 ]; then echo "ArrayTaskThrottle=$th: resubmit with %4 (at most four GPUs at once)"; echo "EXIT 2 $(date -Is)"; exit 2; fi
if [ -z "$th" ] || [ "$th" -eq 0 ]; then echo "WARNING: array throttle not seen (${th:-none}); this template must run with --array=...%4"; fi
if [ ! -d "$NG/images" ]; then echo "no \$NG/images on $(hostname): submit with -w <the host that holds the image shards>"; echo "EXIT 2 $(date -Is)"; exit 2; fi
T=$1 C=$2 P=$3; shift 3; F=0
if [ $# -gt 0 ] && [[ $1 =~ ^[0-9]+$ ]]; then F=$1; shift; fi
A=$((F + SLURM_ARRAY_TASK_ID * P)); B=$((A + P)); JID=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}; L=$(squeue -h -j "${JID:-$SLURM_JOB_ID}" -o %L 2>/dev/null | head -n 1)
python nextgen/label.py --teacher "$T" --cam "$C" --shards "$A:$B" --root "$NG" --device cuda ${L:+--time-left "$L"} "$@"; c=$?
echo "EXIT $c $(date -Is)"; exit $c
