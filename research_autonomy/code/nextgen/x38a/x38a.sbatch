#!/bin/bash
#SBATCH -p unlimited
#SBATCH -n 1
#SBATCH -G 1
#SBATCH --mem=40G
#SBATCH -t 04:00:00
#SBATCH -J x38a
#SBATCH -o /common/users/%u/vo/slurm/%x_%A_%a.out.txt
# X38a launcher, one step per job. Run order, times and costs: research_autonomy/experiments/X38a_scale_transfer/RUN_ORDER.md
# usage: sbatch -J x38a_<step> [-w <host>] [-t HH:MM:SS] [--array=...%4] x38a.sbatch <step> [args...]
#   test                                                            CPU; the X38a tests in this environment (made-up data, no weights)
#   ingest  <C1 view dirs, comma> <C1 source dirs, comma> <root>   CPU (needs -w ilab1, where C1 lives); writes C1 shards from 900000 (stop+gate from 950000) and $X/home.json
#   files   <list out>                                              CPU (on ilab1): the report-tier panel files under /freespace/local/$USER (dev_score.py files)
#   stage   out <name> <src dir> [<list>]                           CPU, on the source host: src dir (or the listed paths, relative to it) -> $X/stage/<name> + SHA256SUMS
#   stage   in <name> <dest dir>                                    CPU, on ilab3: checksums verified, copied into dest without overwriting, verified again (VERIFIED)
#   audit                                                           GPU: the stratified audit list (100 train-site photos per C1 family, seed 0) -> $NG/x38a/audit_fp32,
#                                                                   fp32 labels of the bf16 teachers there, then build_targets.py audit -> $X/audit.json (exit 5 = FLAG; RULES §12.3)
#   base    <shards per task> <first shard>                         GPU; array task a: shards first+a*per .. first+(a+1)*per-1 (done shards skipped)
#   targets <first shard> <end shard> [--no-teachers]               CPU; exit 6 = shards still wait for labels (rerun later)
#   dedupe                                                          CPU (ilab3, after the report panels are copied): web shards 0-58 against every dev photo
#   merge                                                           CPU; $X/targets/targets.jsonl; exit 2 = a part missing, teachers missing or the B check failed
#   timing  <arm>                                                   GPU; a fresh 250-step run (hard cap) of arm a..d, c48: steady speed over steps 50-250, memory; never a result
#   fit     <arm> <seed> [key=value ...]                            GPU; run dir $X/runs/<arm><seed>$RUN_TAG, resume state in $NG/x38a/state/<arm><seed>$RUN_TAG;
#                                                                   key=value only for the one amendment of RULES §6 (with RUN_TAG set), never otherwise
#   dev     <runs, comma, or none> <n parts> [<sets, comma>]        GPU; array task = part; parts named by $RUN_TAG and the run list; sets: only those
#   power   [<moge2_vitb evaluate.py records glob>]                 CPU; B's errors only (else the B-only dev pass in $DV); before any arm's dev output
#   validity                                                        CPU; arm a's home slope (exit 4 = fails, 2 = refused); after a0-a2, before any other arm
#   verdict [readout.py options]                                    CPU
#   export                                                          CPU; $X/judge_records for nextgen/judge.py (the recount)
# Environment: DEV_MANIFEST (required by files, dedupe, fit, dev, power, validity, verdict, export: the frozen manifest; its sha256 is checked against frozen.json),
#   TARGETS (default $X/targets/targets.jsonl), DEV_OUT (default $X/dev), RUN_TAG ('' or _lr3), DECISION (default $X/decision.json: D1's cuts and the run tag).
# Every step prints HOST/JOB/GPU/CPUs first and EXIT <code> last. CPU steps still hold the one GPU of this template; RUN_ORDER.md counts them.
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp HF_HOME=/common/users/$USER/vo/weights/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 PYTHONUNBUFFERED=1
export NG=${NG:-/freespace/local/$USER/ng} X=${X38A:-/common/users/$USER/vo/x38a}; T=${TARGETS:-$X/targets/targets.jsonl}; DV=${DEV_OUT:-$X/dev}; DEC=${DECISION:-$X/decision.json}
mkdir -p $TMPDIR $X; . $VO/env/bin/activate; cd $VO/code/ra
echo "HOST $(hostname) JOB ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-none} $(date -Is) ARGS $* CPUS nproc=$(nproc) slurm=${SLURM_CPUS_ON_NODE:-?}"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
S=nextgen/x38a; JID=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}; L=$(squeue -h -j "${JID:-$SLURM_JOB_ID}" -o %L 2>/dev/null | head -n 1); step=$1; shift
need_manifest() { [ -n "$DEV_MANIFEST" ] || { echo "STOP: export DEV_MANIFEST=/common/users/\$USER/vo/ng_dev/manifest.json (the frozen manifest) first"; return 2; }; }
case $step in
  test)    python -m pytest $S/test_x38a.py -q -p no:cacheprovider ;;
  ingest)  python $S/ingest_c1.py --views "$1" --sources "$2" --root "$3" --home-out $X/home.json --workers 4 ;;
  files)   need_manifest && python $S/dev_score.py files --manifests "$DEV_MANIFEST" --base /freespace/local/$USER --out "$1" ;;
  stage)   G=$X/stage/$2
           if [ "$1" = out ]; then mkdir -p $G && if [ -n "$4" ]; then rsync -a --files-from="$4" "$3"/ $G/; else rsync -a "$3"/ $G/; fi && du -s --si $G &&
                (cd $G && find . -type f ! -name 'SHA256SUMS*' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.part && mv SHA256SUMS.part SHA256SUMS) && echo "STAGED $(wc -l < $G/SHA256SUMS) files"
           elif [ "$1" = in ]; then (cd $G && sha256sum -c --quiet SHA256SUMS) && mkdir -p "$3" && rsync -a --ignore-existing --exclude 'SHA256SUMS*' $G/ "$3"/ &&
                (cd "$3" && sha256sum -c --quiet $G/SHA256SUMS) && echo "VERIFIED $(wc -l < $G/SHA256SUMS) files in $3; now remove $G by hand"
           else echo "stage out|in <name> <dir> [<list>]"; false; fi ;;
  audit)   A=$NG/x38a/audit_fp32; python $S/build_targets.py audit-list --root $NG --out $A --per 100 --seed 0; c=$?
           if [ $c = 0 ]; then for t in moge2 metricanything_pointmap foundationgeo; do python nextgen/label.py --teacher $t --cam U --shards 990000:990001 --root $A --dtype fp32 --device cuda || c=1; done; fi
           [ $c = 0 ] && python $S/build_targets.py audit --root $NG --fp32-root $A --out $X/audit.json ;;
  base)    A=$(( ${2:-0} + ${SLURM_ARRAY_TASK_ID:-0} * $1 )); python $S/base_run.py --root $NG --shards $A:$(( A + $1 )) --device cuda ${L:+--time-left "$L"} ;;
  targets) python $S/build_targets.py --root $NG --shards $1:$2 --out $X/targets --workers 4 "${@:3}" ;;
  dedupe)  need_manifest && python $S/build_targets.py dedupe --manifest "$DEV_MANIFEST" --root $NG --shards 0:59 --out $X/targets/dev_dedupe.json ;;
  merge)   python $S/build_targets.py merge --out $X/targets --root $NG --web 0:59 --dedupe $X/targets/dev_dedupe.json ;;
  timing)  rm -rf $NG/x38a/state/timing_$1 $X/timing/$1 && need_manifest &&
           python $S/train_tower.py --targets $T --root $NG --arm $1 --out $X/timing/$1 --state-dir $NG/x38a/state/timing_$1 --device cuda --exclude "$DEV_MANIFEST" limit=250 time_from=50 save_every=1000000 monitor_every=1000000 ;;
  fit)     need_manifest && python $S/train_tower.py --targets $T --root $NG --arm $1 --out $X/runs/$1$2${RUN_TAG:-} --state-dir $NG/x38a/state/$1$2${RUN_TAG:-} --device cuda --exclude "$DEV_MANIFEST" seed=$2 "${@:3}" ;;
  dev)     need_manifest && python $S/dev_score.py --manifests "$DEV_MANIFEST" --runs "$1" --tag "${RUN_TAG:-}" --out $DV --part ${SLURM_ARRAY_TASK_ID:-0}/$2 ${3:+--sets "$3"} --device cuda ;;
  power)   need_manifest && if [ -n "$1" ]; then python $S/readout.py power --manifest "$DEV_MANIFEST" --b-records "$1" --out $X/power.json; else python $S/readout.py power --manifest "$DEV_MANIFEST" --dev $DV --out $X/power.json; fi ;;
  validity) need_manifest && python $S/readout.py validity --manifest "$DEV_MANIFEST" --decision $DEC --dev $DV --out $DV/validity${RUN_TAG:-}.json ;;
  verdict) need_manifest && python $S/readout.py verdict --manifest "$DEV_MANIFEST" --decision $DEC --dev $DV --power $X/power.json --out $X/readout.json "$@" ;;
  export)  need_manifest && python $S/readout.py export --manifest "$DEV_MANIFEST" --decision $DEC --dev $DV --out $X/judge_records ;;
  *)       echo "unknown step $step"; false ;;
esac
c=$?; echo "EXIT $c $(date -Is)"; exit $c
