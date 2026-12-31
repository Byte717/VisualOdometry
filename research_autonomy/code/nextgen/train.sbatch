#!/bin/bash
#SBATCH -p unlimited
#SBATCH -n 1
#SBATCH -G 4
#SBATCH --mem=128G
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@600
#SBATCH -o /common/users/%u/vo/slurm/%x_%j.log
# X38 student trainer, one node, one process per GPU (torchrun). Detached by sbatch; survives logout.
# usage: sbatch -J x38_<run> -w <node holding $NG> [-G 2] [-t ..] [-d afterany:<job>] train.sbatch configs/<arm>.json <run> [--set key=json ...]
#   e.g. sbatch -J x38_p2a -w ilab1 train.sbatch configs/p2a_selfdistill_vitb.json p2a_s0
# The run directory $RUNS/<run> holds checkpoints, metrics.jsonl, events.jsonl, run_info.json, ema_model.pt. Rerunning the same
# command resumes from its latest checkpoint (the configuration must be identical). Ten minutes before the time limit Slurm sends
# TERM to this script, which writes STOP; the trainer saves at the next step boundary and exits 3 (resumable; torchrun then reports
# a non-zero exit: the event "stopped" in events.jsonl tells a planned stop from a failure). Chain a
# continuation with -d afterany:<job> and the same arguments. Small logs are copied to /common at the end (EMA too if COPY_EMA=1).
# Monitor: tail -f /common/users/$USER/vo/slurm/x38_<run>_<job>.log; tail -n 2 $RUNS/<run>/metrics.jsonl (on the node).
export VO=/common/users/$USER/vo TMPDIR=${NG_TMP:-/freespace/local/$USER/tmp} HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}     # view sizes vary per step (TRAIN_SMOKE.md)
export NG=${NG:-/freespace/local/$USER/ng} NG_GT=${NG_GT:-/freespace/local/$USER/ng_gt} NG_THIRD_PARTY=${NG_THIRD_PARTY:-$VO/code/third_party}
# weights: the makers' normal-variant snapshots in the HF cache (models.py REPOS); the trainer resolves the glob like models.py snap()
export MOGE2_VITB="${MOGE2_VITB:-$VO/weights/hf/hub/models--microsoft--moge-2-vitb-normal/snapshots/*/model.pt}"
export MOGE2_VITS="${MOGE2_VITS:-$VO/weights/hf/hub/models--microsoft--moge-2-vits-normal/snapshots/*/model.pt}"
# dev manifest (prep_dev.py): required; the trainer drops its exclude_from_training families and sites and stops if the file is missing
export NG_DEV_MANIFEST="${NG_DEV_MANIFEST:-$VO/ng_dev/manifest.json}"
RUNS=${RUNS:-$NG/runs} CODE=${CODE:-$VO/code/ra} OUT=${OUT:-$VO/ng_runs}     # CODE, OUT: another code copy / log copy (e.g. a smoke test's)
CFG=$1; NAME=$2; shift 2
[ -n "$CFG" ] && [ -n "$NAME" ] || { echo "usage: sbatch train.sbatch CONFIG RUN [--set k=v ...]"; exit 2; }
mkdir -p $TMPDIR $RUNS/$NAME; . $VO/env/bin/activate; cd $CODE/nextgen || exit 2
NGPU=$(python -c 'import torch; print(torch.cuda.device_count())')
echo "HOST $(hostname) JOB $SLURM_JOB_ID $(date -Is) CFG $CFG RUN $RUNS/$NAME NGPU $NGPU ARGS $*"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rm -f $RUNS/$NAME/STOP
trap 'echo "TERM $(date -Is): STOP written"; touch $RUNS/$NAME/STOP' TERM
torchrun --standalone --nnodes 1 --nproc_per_node $NGPU train_student.py --config $CFG --workspace $RUNS/$NAME "$@" &
PID=$!
wait $PID; c=$?
while kill -0 $PID 2>/dev/null; do wait $PID; c=$?; done      # a trapped TERM interrupts wait; wait for the trainer's own exit
mkdir -p $OUT/$NAME
cp -p $RUNS/$NAME/metrics.jsonl $RUNS/$NAME/events.jsonl $RUNS/$NAME/run_info.json $OUT/$NAME/ 2>/dev/null
[ "${COPY_EMA:-0}" = 1 ] && [ -f $RUNS/$NAME/ema_model.pt ] && cp -p $RUNS/$NAME/ema_model.pt $OUT/$NAME/
# IDENTITY=1 (P2(a), P2_RULES.md v3 section 6): after a finished run, the weight-identity check (raw weights and EMA of the last checkpoint
# against the initial weights, p2_identity.py); its exit code becomes the job's, so a job chained with -d afterok:<job> starts only on a PASS.
if [ $c = 0 ] && [ "${IDENTITY:-0}" = 1 ]; then
  python p2_identity.py $RUNS/$NAME/checkpoints/$(cat $RUNS/$NAME/checkpoints/latest.txt) $(ls -1 $MOGE2_VITB | head -1) --out=$OUT/$NAME/identity.json; c=$?
  echo "IDENTITY EXIT $c"
fi
echo "EXIT $c $(date -Is)"; exit $c
