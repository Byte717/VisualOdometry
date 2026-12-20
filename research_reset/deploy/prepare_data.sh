#!/usr/bin/env bash
# CPU-ONLY data preparation (no GPU needed: run it on a cheap CPU instance or locally, with $RR_DATA on persistent storage, BEFORE a GPU is attached).
#   prepare_data.sh accept            interactive: shows the dataset licences and records YOUR acceptance (nothing is downloaded without it)
#   prepare_data.sh sample            ~100 MB validation sample (2-3 scenes per dataset) + real-sample validation report
#   prepare_data.sh pilot [FRAMES]    published-weight pilot corpus (default 30000 frames); resumable; verifies integrity; writes manifests + DATA_READY
#   prepare_data.sh status | verify
# Env: RR_DATA, CAP_GB (cumulative download cap across shards, default 60), SHARDS (parallel processes, default 6), DATASETS (comma list; default all that are available).  IRS is manual: put the extracted archive in $RR_DATA/raw/irs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_venv
CAP_GB="${CAP_GB:-60}"
DS_ARG=""; [ -n "${DATASETS:-}" ] && DS_ARG="--datasets $DATASETS"
CLI=(py -W ignore -m research_reset.prep.cli)
case "${1:-}" in
  accept)
    cat "$DEPLOY_DIR/licences.txt"
    read -r -p "Type exactly 'I ACCEPT' to record YOUR acceptance of the ARKitScenes, Argoverse 2 and Taskonomy terms above: " a
    [ "$a" = "I ACCEPT" ] || { echo "not accepted; nothing recorded"; exit 1; }
    printf '{"accepted_by_owner_at": "%s", "datasets": ["ARKitScenes", "Argoverse2", "Taskonomy"], "host": "%s"}\n' "$(date -u +%FT%TZ)" "$(hostname)" > "$RR_DATA/LICENCES_ACCEPTED.json"
    log "recorded $RR_DATA/LICENCES_ACCEPTED.json" ;;
  sample|pilot)
    [ -f "$RR_DATA/LICENCES_ACCEPTED.json" ] || { echo "run 'prepare_data.sh accept' first (the tool never accepts licences for you)"; exit 2; }
    MODE="$1"; FR="${2:-30000}"
    SH="${SHARDS:-6}"                                   # parallel worker processes (network-bound); each resumes from its own state files
    for attempt in 1 2 3; do
      pids=(); fail=0
      for i in $(seq 0 $((SH-1))); do
        "${CLI[@]}" run --root "$RR_DATA" --mode "$MODE" --frames "$FR" --cap-gb "$CAP_GB" --shard "$i/$SH" $DS_ARG > "$LOGDIR/$(ts)_prepare_${MODE}_s${i}.log" 2>&1 &
        pids+=($!)
      done
      for p in "${pids[@]}"; do wait "$p" || fail=1; done
      [ "$fail" = 0 ] && break || { log "attempt $attempt incomplete (watchdog/network/cap); resuming remaining groups"; sleep 20; }
    done
    run_logged verify "${CLI[@]}" verify --root "$RR_DATA" $DS_ARG
    run_logged manifest "${CLI[@]}" manifest --root "$RR_DATA" --mode "$MODE" $DS_ARG
    [ "$MODE" = sample ] && run_logged validate "${CLI[@]}" validate --root "$RR_DATA" --mode sample $DS_ARG --keep-raw || true
    sha256sum "$RR_DATA/manifests/corpus_manifest.json" > "$RR_DATA/DATA_READY"; log "DATA_READY ($MODE)"; "${CLI[@]}" status --root "$RR_DATA" $DS_ARG ;;
  status) "${CLI[@]}" status --root "$RR_DATA" $DS_ARG ;;
  verify) "${CLI[@]}" verify --root "$RR_DATA" $DS_ARG ;;
  *) echo "usage: $0 accept|sample|pilot [FRAMES]|status|verify"; exit 2 ;;
esac
