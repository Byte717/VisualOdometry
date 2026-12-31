#!/bin/bash
# Throughput options for the P2/P3 recipe (Y2, lead R3 (3); results in TRAIN_SPEED.md). One GPU. For each option of profile_step.py
# OPTIONS: (1) memory at the worst view (450k px, the option's top token count; 2 steps) for the batch sizes in $BS, largest first,
# keeping the first that fits; (2) throughput over the training view distribution at that batch ($STEPS steps after 2 warm-up steps;
# the views are the same sequence for every option except the token range). Summary: views/s, peak memory, allocator retries,
# data-loader wait and the projected GPU-h of P2 (2,000 x 32 views) and P3 (4,000 x 32), training steps only (no probe, checkpoints,
# or evaluation).
#   desktop (idle; nobody logged in): SMOKE=/common/users/$USER/tmp_y2/ng_smoke BS="2 1" nice -n 10 bash bench_options.sh
#   Slurm (ilab3, 1 GPU): sbatch -p unlimited -n 1 -G 1 -w ilab3 -t 0:30:00 -J y2_bench -o /common/users/$USER/vo/slurm/%x_%j.log \
#                           --wrap "BS='4 2' bash /common/users/$USER/vo/code/ra_y2/nextgen/bench_options.sh"
set -u
export VO=/common/users/$USER/vo
CODE=${CODE:-$VO/code/ra_y2}
export HF_HOME=$VO/weights/hf HF_HUB_OFFLINE=1 NG_THIRD_PARTY=${NG_THIRD_PARTY:-$VO/code/third_party} PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export MOGE2_VITB="${MOGE2_VITB:-$VO/weights/hf/hub/models--microsoft--moge-2-vitb-normal/snapshots/*/model.pt}"
export NG_DEV_MANIFEST="${NG_DEV_MANIFEST:-$VO/ng_dev/manifest.json}"
SMOKE=${SMOKE:-/freespace/local/$USER/ng_smoke}
WS=${BENCH_WS:-/freespace/local/$USER/y2_bench}
OUTD=${BENCH_OUT:-$VO/ng_runs/y2_bench_$(hostname -s)_${SLURM_JOB_ID:-local_$(date +%m%d_%H%M)}}
CFG=${CFG:-configs/p2a_stored_vitb.json}         # stored labels (P2(a') and every P3 arm); option 'online' adds P2(a)'s teacher
OPTS=${OPTS:-"base tok2500 freeze4 freeze6 nockpt ckpt_encoder combo4 combo6 online"}
BS=${BS:-"4 2"}; STEPS=${STEPS:-24}
mkdir -p $WS $OUTD
exec > >(tee -a $OUTD/bench.log) 2>&1
echo "BENCH $(hostname -s) job ${SLURM_JOB_ID:-none} $(date -Is) code $CODE data $SMOKE out $OUTD options $OPTS batches $BS steps $STEPS"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
if [ -z "${SLURM_JOB_ID:-}" ]; then
    u=$(who | wc -l); m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$u" = 0 ] && [ "$m" -lt 500 ] || { echo "NOT IDLE: users=$u gpu=${m}MiB"; exit 9; }
fi
cd $CODE/nextgen || exit 2
sha256sum train_student.py fastloss.py profile_step.py $CFG | cut -c1-16
SRC='[{"name": "smoke", "root": "'$SMOKE'", "kind": "pseudo", "exclude_keys": []}]'
DATASET=(--set "data.sources=$SRC" --set data.max_photos=null)
PY=$VO/env/bin/python
for o in $OPTS; do
    case $o in tok2500|combo*) TOP=2500 ;; *) TOP=3600 ;; esac
    ok=""
    for b in $BS; do                                 # largest batch first; a batch counts only if the worst view AND the random run fit
        rm -rf $WS/ws
        $PY profile_step.py --config $CFG --workspace $WS/ws --out $OUTD/${o}_worst_B$b.json --option $o "${DATASET[@]}" --B $b \
            --area 450000 --tokens $TOP --steps 2 --parts 0 > $OUTD/${o}_worst_B$b.log 2>&1
        rc=$?
        echo "$o worst view B$b exit $rc $(grep -h '"device"\|"oom"' $OUTD/${o}_worst_B$b.log | cut -c1-200)"
        [ $rc = 0 ] || continue
        rm -rf $WS/ws
        $PY profile_step.py --config $CFG --workspace $WS/ws --out $OUTD/${o}_random_B$b.json --option $o "${DATASET[@]}" --B $b \
            --random-views --steps $STEPS --parts 0 > $OUTD/${o}_random_B$b.log 2>&1
        rc=$?
        echo "$o random views B$b exit $rc $(grep -h '"device"\|"oom"' $OUTD/${o}_random_B$b.log | cut -c1-300)"
        [ $rc = 0 ] && { ok=$b; break; }
        rm -f $OUTD/${o}_random_B$b.json
    done
    [ -z "$ok" ] && echo "$o: no batch in '$BS' fits"
done
rm -rf $WS/ws
$PY - $OUTD <<'EOF'
import glob, json, os, sys
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, '*_random_B*.json'))):
    r = json.load(open(f))
    if r.get('oom') or r.get('views_per_s') is None:
        continue
    o = '+'.join(r['options'])
    w = json.load(open(f.replace('_random_', '_worst_')))
    rows.append((o, r['B'], r['views_per_s'], w.get('mem_gb') or 0.0, r.get('mem_gb') or 0.0, r.get('alloc_retries') or 0, r.get('data_s') or 0.0,
                 r.get('projected_gpu_h') or {}, r['device']))
print(f"{'option':14s} {'B':>2s} {'views/s':>8s} {'worst GiB':>9s} {'run GiB':>8s} {'retries':>7s} {'data s':>7s} {'P2 GPU-h':>8s} {'P3 GPU-h':>8s}")
for o, B, v, mw, mr, ra, ds, g, dev in rows:
    print(f"{o:14s} {B:2d} {v:8.2f} {mw:9.2f} {mr:8.2f} {ra:7d} {ds:7.1f} {g.get('P2', 0):8.1f} {g.get('P3', 0):8.1f}")
print('device', rows[0][-1] if rows else '-')
json.dump([dict(zip(('option', 'B', 'views_per_s', 'worst_mem_gb', 'run_mem_gb', 'alloc_retries', 'data_s', 'gpu_h', 'device'), r)) for r in rows],
          open(os.path.join(d, 'summary.json'), 'w'), indent=1)
EOF
echo "END $(date -Is)"
