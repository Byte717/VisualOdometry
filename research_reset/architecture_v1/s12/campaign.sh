#!/bin/bash
# Local-only, serial stages. An existing numerical worker keeps priority.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source /Users/Shared/Code/Globals/globalEnv/bin/activate

scratch="$PWD/DepthModelMax_Research/.scratch/research_reset_s12"
module=research_reset.architecture_v1.s12
mkdir -p "$scratch/logs" "$scratch/tmp"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HOME="$scratch/hf" TORCH_HOME="$scratch/torch" TMPDIR="$scratch/tmp"

run() {
    local id=$1 status=0
    shift
    python -u -m "$module.$1" "${@:2}" 2>&1 | tee -a "$scratch/logs/$id.log" || status=$?
    printf '%s\n' "$status" > "$scratch/logs/$id.exit"
    return "$status"
}

case "${1:-}" in
    acquire)
        # Call only after the owner approves all six caps documented in DATA_PLAN.md.
        failed=0
        shift
        if [ "$#" -eq 0 ]; then
            set -- replay taskonomy hypersim tartanair booster spectra
        fi
        for source in "$@"; do
            case "$source" in
                replay) run replay stage_training replay --approved-bytes 430000000 || failed=1 ;;
                taskonomy) run taskonomy stage_training taskonomy --approved-bytes 2400000000 || failed=1 ;;
                hypersim) run hypersim stage_training hypersim --approved-bytes 260000000 || failed=1 ;;
                tartanair) run tartanair stage_training tartanair --approved-bytes 240000000 || failed=1 ;;
                booster) run booster booster --stage 1360000000 || failed=1 ;;
                spectra) run spectra spectra --stage-final 110000000 || failed=1 ;;
                *) printf 'Unknown acquisition source: %s\n' "$source" >&2
                   exit 2 ;;
            esac
        done
        exit "$failed"
        ;;
    fit)
        export HF_HUB_OFFLINE=1
        for source in replay taskonomy hypersim tartanair; do
            manifest="$scratch/$source/manifest.json"
            if [ ! -s "$manifest" ] || ! grep -q '"complete": true' "$manifest"; then
                printf 'Incomplete fitting corpus: %s\n' "$manifest" >&2
                exit 2
            fi
        done
        run validation validate
        for arm in R50 R130 R158 S164; do
            dir="$scratch/runs/$arm"
            if [ -f "$dir/done.json" ] && grep -q '"finished": true' "$dir/done.json"; then
                continue
            fi
            options=(--wait-for-slot)
            if [ -f "$dir/latest.pt" ]; then
                options+=(--resume)
            fi
            run "$arm" train "$arm" "${options[@]}"
        done
        run selection evaluate freeze
        ;;
    evaluate)
        export HF_HUB_OFFLINE=1
        run confirmation evaluate confirm --wait-for-slot
        run final evaluate final --wait-for-slot
        ;;
    *)
        printf 'Usage: bash %s {acquire|fit|evaluate}\n' "$0" >&2
        exit 2
        ;;
esac
