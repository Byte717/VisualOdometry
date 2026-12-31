#!/bin/bash
# X38 student-trainer CUDA smoke (Y2; results in TRAIN_SMOKE.md). Not a training run: CUDA/bf16 path, loss falling, resume, DDP replica
# agreement, peak memory, throughput, data-loader waits, largest batch per GPU. P2(a) recipe (MoGe-2 ViT-B on its own U labels) on the
# 40-photo smoke shard, run through train.sbatch (torchrun) from $CODE exactly as a campaign would, except: steps $STEPS, warm-up 20,
# effective batch $E, probe on 8 photos every 50 steps, and no excluded_after_shard list (the smoke shard has none: exclude_keys []).
# The dev manifest is the real one ($VO/ng_dev/manifest.json; NG_DEV_MANIFEST overrides).
#   Slurm, 2 GPUs: sbatch -p unlimited -n 1 -G 2 -w ilab3 -t 0:30:00 --mem=64G -J y2_smoke -o /common/users/$USER/vo/slurm/%x_%j.log \
#                    --wrap "bash /common/users/$USER/vo/code/ra_y2/nextgen/train_smoke.sh"
#   desktop, 1 GPU (idle, nobody logged in): SMOKE_DATA=/common/users/$USER/tmp_y2/ng_smoke SMOKE_WS=/freespace/local/$USER/y2_smoke \
#                    STEPS=120 STOP_AT=50 BATCHES="1 2 3" nice -n 10 bash train_smoke.sh
#                    (desktop /tmp has a 2 GB per-user quota, less than one ViT-B checkpoint; `python` has a local /freespace/local)
# Phases (a summary is rewritten after each, so a time-out keeps the finished ones):
#   ddp    (>= 2 GPUs) 2 GPUs x batch 4, 1 micro-step; TERM to train.sbatch's shell once step $STOP_AT is logged (as Slurm's
#          --signal=B:TERM does) -> STOP -> save, exit 3; the same command again resumes to $STEPS
#   one    1 GPU x batch $ONE_B, $E / $ONE_B micro-steps (with 2 GPUs: uninterrupted, the reference for ddp: same chunks and views;
#          with 1 GPU: interrupted and resumed like ddp)
#   batch  largest batch_per_gpu at the worst-case view (450k px, 3600 tokens, aspect 1.3; 3 steps each, sizes $BATCHES, stops at the
#          first failure); with 2 GPUs it runs on the second GPU beside one
# Output: $SMOKE_OUT/{summary.json, smoke.log, <phase>.log, runs/<run>/{metrics,events}.jsonl, run_info.json}; checkpoints stay in
# $SMOKE_WS and are deleted at the end (KEEP_WS=1 keeps them).
set -u
export VO=/common/users/$USER/vo
export CODE=${CODE:-$VO/code/ra_y2}
DATA=${SMOKE_DATA:-/freespace/local/$USER/ng_smoke}
export RUNS=${SMOKE_WS:-/freespace/local/$USER/tmp/y2_smoke}
OUTD=${SMOKE_OUT:-$VO/ng_runs/y2_smoke_$(hostname -s)_${SLURM_JOB_ID:-local}}
export OUT=$OUTD/runs
STEPS=${STEPS:-200}; STOP_AT=${STOP_AT:-80}; E=${E:-8}; ONE_B=${ONE_B:-4}; BATCHES=${BATCHES-"2 4 6 8 10 12 16 20 24"}     # BATCHES="" skips the probe
mkdir -p $RUNS $OUT
exec > >(tee -a $OUTD/smoke.log) 2>&1
IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0}"
NGPU=${#G[@]}
echo "SMOKE $(hostname -s) job ${SLURM_JOB_ID:-none} $(date -Is) code $CODE data $DATA ws $RUNS out $OUTD gpus ${G[*]}"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
( cd $CODE/nextgen && sha256sum train_student.py targets.py augment.py train.sbatch configs/base.json configs/p2a_selfdistill_vitb.json )
CFG=configs/p2a_selfdistill_vitb.json
SRC='[{"name": "smoke", "root": "'$DATA'", "kind": "pseudo", "exclude_keys": []}]'
COMMON=(--set "data.sources=$SRC" --set data.max_photos=null --set steps=$STEPS --set effective_batch=$E --set optim.warmup=20
        --set checkpoint_every=50 --set probe.n=8 --set probe.every=50)

run() {        # run GPUS NAME [--set ...]: train.sbatch in the foreground
    local gpus=$1 name=$2; shift 2
    CUDA_VISIBLE_DEVICES=$gpus bash $CODE/nextgen/train.sbatch $CFG $name "$@" > $OUTD/$name.log 2>&1
}
last_step() { grep -o '^{"step": [0-9]*' $RUNS/$1/metrics.jsonl 2>/dev/null | tail -n 1 | grep -o '[0-9]*$'; }
run_term_resume() {     # as run, but TERM to train.sbatch's shell at step >= STOP_AT, then the same command again
    local gpus=$1 name=$2; shift 2
    CUDA_VISIBLE_DEVICES=$gpus bash $CODE/nextgen/train.sbatch $CFG $name "$@" > $OUTD/$name.part1.log 2>&1 &
    local pid=$! s
    while kill -0 $pid 2>/dev/null; do
        s=$(last_step $name); if [ -n "$s" ] && [ "$s" -ge $STOP_AT ]; then echo "$(date -Is) $name: step $s, TERM"; kill -TERM $pid; break; fi
        sleep 2
    done
    wait $pid; local c1=$?
    echo "$(date -Is) $name part 1 exit $c1 (3 = planned stop)"
    run $gpus $name "$@"; local c2=$?
    echo "$(date -Is) $name part 2 exit $c2"
    echo "$name	$c1	$c2" >> $OUTD/exits.tsv
}
batch_probe() {         # batch_probe GPU
    local g=$1 b c
    for b in $BATCHES; do
        run $g batch_b$b "${COMMON[@]}" --set steps=3 --set batch_per_gpu=$b --set effective_batch=$b --set probe.n=0 --set checkpoint_every=0 \
            --set "augment.image_area=[450000,450000]" --set "augment.tokens=[3600,3600]" --set "augment.aspect=[1.3,1.3]"
        c=$?
        echo "$(date -Is) batch $b exit $c oom $(grep -c -i 'out of memory' $OUTD/batch_b$b.log)"
        echo "batch_b$b	$c	-" >> $OUTD/exits.tsv
        rm -rf $RUNS/batch_b$b
        [ $c -eq 0 ] || break
    done
}
summary() {
    $VO/env/bin/python - "$OUTD" <<'EOF'
import json, sys, statistics as st
from collections import Counter
from pathlib import Path
out = Path(sys.argv[1])
def rows(p):
    return [json.loads(x) for x in open(p)] if p.exists() else []
S = {'exits': [l.split('\t') for l in open(out / 'exits.tsv').read().split('\n') if l] if (out / 'exits.tsv').exists() else [], 'runs': {}}
for d in sorted((out / 'runs').glob('*')):
    M = [m for m in rows(d / 'metrics.jsonl') if 'loss' in m]
    P = [m for m in rows(d / 'metrics.jsonl') if any(k.startswith('probe/') for k in m)]
    E = rows(d / 'events.jsonl')
    info = json.loads((d / 'run_info.json').read_text()) if (d / 'run_info.json').exists() else {}
    r = {k: info.get(k) for k in ('host', 'device_name', 'world', 'batch_per_gpu', 'accum', 'effective_batch', 'bf16', 'torch', 'python', 'code')}
    r['pool'] = [(p['name'], p['photos'], p.get('dropped')) for p in info.get('pool', [])]
    r['dev_manifest'] = info.get('dev_manifest')
    r['events'] = dict(Counter(e['event'] for e in E))
    r['ddp_check'] = [(e['step'], e['equal']) for e in E if e['event'] == 'ddp_check']
    r['resume'] = [(e['step'], e.get('world_was')) for e in E if e['event'] == 'resume']
    r['stopped_at'] = [e['step'] for e in E if e['event'] == 'stopped']
    r['steps_logged'] = len(M)
    if M:
        W = [m for m in M if m['step'] > 2 and not any(e['event'] == 'resume' and e['step'] + 1 == m['step'] for e in E)] or M  # no warm-up steps
        ss = [m['step_s'] for m in W]
        r['step_s_median'] = st.median(ss)
        r['views_per_s'] = r['effective_batch'] / r['step_s_median'] if r.get('effective_batch') else None
        r['mem_gb_max'] = max(m.get('mem_gb', float('nan')) for m in M)
        r['data_wait_share'] = sum(m['data_s'] for m in W) / max(1e-9, sum(ss))
        r['data_s_max'] = max(m['data_s'] for m in W)
        r['steps_waiting_over_10pct'] = sum(m['data_s'] > 0.1 * m['step_s'] for m in W)
        n = max(1, min(20, len(M) // 4))
        r['loss_first_last'] = {k: (st.mean(m[k] for m in M[:n]), st.mean(m[k] for m in M[-n:])) for k in M[0] if k == 'loss' or k.startswith('loss/')}
        r['first_last_n'] = n
        r['skipped'] = sum(m['skipped'] for m in M)
        r['grad_norm_first_last'] = (M[0]['grad_norm'], M[-1]['grad_norm'])
        r['fallback_frac'] = st.mean(m['fallback_frac'] for m in M)
        r['hw_tokens'] = (min(m['hw'] for m in M), max(m['hw'] for m in M), min(m['tokens'] for m in M), max(m['tokens'] for m in M))
    if P:
        r['probe'] = {m['step']: {k: round(v, 6) for k, v in m.items() if k.startswith('probe/') and ('drift_rms' in k or 'band' in k)} for m in P}
    S['runs'][d.name] = r
R = {d.name: [m for m in rows(d / 'metrics.jsonl') if 'loss' in m] for d in (out / 'runs').glob('*')}
if R.get('y2s_one') and R.get('y2s_ddp'):
    a, b = {m['step']: m for m in R['y2s_one']}, {m['step']: m for m in R['y2s_ddp']}
    common = sorted(set(a) & set(b))
    same = [s for s in common if all(a[s][k] == b[s][k] for k in ('hw', 'tokens', 'label_upsample', 'n_fallback', 'n_views'))]
    rel = {s: abs(a[s]['loss'] - b[s]['loss']) / abs(a[s]['loss']) for s in common}
    S['one_vs_ddp'] = {'steps': len(common), 'same_views': len(same), 'loss_rel_diff_step1': rel.get(1),
                       'loss_rel_diff_max_first10': max(rel[s] for s in common[:10]), 'loss_rel_diff_median': st.median(rel.values()),
                       'loss_rel_diff_max': max(rel.values())}
(out / 'summary.json').write_text(json.dumps(S, indent=1, default=str))
print(json.dumps(S, default=str)[:3000])
EOF
}

T0=$(date +%s)
if [ $NGPU -ge 2 ]; then
    run_term_resume "${G[0]},${G[1]}" y2s_ddp "${COMMON[@]}" --set batch_per_gpu=4
    summary
    run ${G[0]} y2s_one "${COMMON[@]}" --set batch_per_gpu=4 &
    P1=$!
    batch_probe ${G[1]}
    wait $P1; echo "y2s_one	$?	-" >> $OUTD/exits.tsv
else
    batch_probe ${G[0]}
    summary
    FIT=$(awk -F'\t' '$1 ~ /^batch_b/ && $2 == 0 {sub("batch_b", "", $1); print $1}' $OUTD/exits.tsv | sort -n | tail -n 1)
    [ -n "$FIT" ] && [ "$FIT" -lt $ONE_B ] && { echo "batch $ONE_B does not fit the worst-case view: one runs with batch $FIT"; ONE_B=$FIT; }
    run_term_resume ${G[0]} y2s_one "${COMMON[@]}" --set batch_per_gpu=$ONE_B
fi
summary
echo "SMOKE END $(date -Is) wall $(( $(date +%s) - T0 )) s"
[ "${KEEP_WS:-0}" = 1 ] || rm -rf $RUNS/y2s_ddp $RUNS/y2s_one $RUNS/batch_b*
