#!/bin/bash
# Local Session 11 sequence. Run from the repository; shell output records stage boundaries.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source /Users/Shared/Code/Globals/globalEnv/bin/activate

dir=research_reset/architecture_v1/s11
scratch=DepthModelMax_Research/.scratch/research_reset_s11
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HOME="$PWD/$scratch/hf" TORCH_HOME="$PWD/$scratch/torch"
export RR_S11_SOURCE="${RR_S11_SOURCE:-$PWD/$scratch/campaign-source-v4.tar}"
module=research_reset.architecture_v1.s11
stage=${1:-sequence}
common=(--steps 384 --stop-at 192 --interval 64 --accum 1 --views 2 --unfreeze-at 64 \
        --resolution-at 97 --seconds 1500)

run() {
    local id=$1 status=0
    shift
    printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$id"
    python -u -m "$module.train" "$id" "$@" 2>&1 | tee -a "$scratch/$id.log" || status=$?
    printf '%s\n' "$status" >"$scratch/$id.exit"
    return "$status"
}

fit() {
    local id=$1 workspace="$scratch/runs/$1"
    shift
    if [ -s "$scratch/$id.matched" ] && [ -s "$workspace/latest.pt" ]; then
        return 0
    fi
    local status=0
    if [ -f "$workspace/latest.pt" ]; then
        run "$id" "${common[@]}" "$@" --resume || status=$?
    else
        run "$id" "${common[@]}" "$@" || status=$?
    fi
    if [ "$status" -eq 0 ]; then
        date -u +%FT%TZ >"$scratch/$id.matched"
    fi
    return "$status"
}

require_preflight() {
    test -s "$RR_S11_SOURCE"
    test -s "$dir/results/resume_check.json"
    selected=$(cat "$scratch/selected-scope")
    case "$selected" in
        late) primary=R50L11 ;;
        frozen) primary=R50F11 ;;
        *) return 2 ;;
    esac
}

check_resume() {
    local scope=$1 tag=$2
    local options=(--steps 4 --interval 2 --accum 1 --views 2 --expanded --unfreeze-at 1 --seconds 150 --encoder "$scope")
    run "RESUME11_$tag" "${options[@]}" --stop-at 2 &&
        run "RESUME11_$tag" "${options[@]}" --resume &&
        run "REFERENCE11_$tag" "${options[@]}" &&
        python -u -m "$module.replay" verify-resume "RESUME11_$tag" "REFERENCE11_$tag"
}

case "$stage" in
    snapshot)
        test ! -e "$RR_S11_SOURCE"
        tar -cf "$RR_S11_SOURCE.part" "$dir"/*.py "$dir"/*.sh "$dir"/*.md "$dir"/extra*.json \
            research_reset/architecture_v1/s10/{__init__,acquire,score,supervision,train}.py \
            research_reset/architecture_v1/s10/{cohort_plan,dataset_manifest}.json \
            research_reset/architecture_v1/s9/{__init__,data,experiment,external,fresh,screen}.py \
            research_reset/configs/upstream_moge2_train_v2.json
        mv "$RR_S11_SOURCE.part" "$RR_S11_SOURCE"
        git rev-parse HEAD >"$scratch/campaign-revision.txt"
        git diff --binary HEAD -- research_reset depthModelMax >"$scratch/campaign-tracked.patch"
        ;;
    preflight)
        test -s "$RR_S11_SOURCE"
        python -m pytest -q "$dir/test_layer_norm.py"
        test -s "$scratch/B11_CACHE.exit" || run B11_CACHE --bench --steps 6 --accum 1 --encoder frozen --repeat-view --seconds 120
        test -s "$scratch/B11_NOCACHE.exit" || run B11_NOCACHE --bench --steps 6 --accum 1 --encoder frozen --repeat-view --no-cache --seconds 120
        if run B11_L2_BLOCK_NORM --bench --steps 8 --accum 2 --encoder late --unfreeze-at 0 --seconds 150 &&
                check_resume late BLOCK_NORM; then
            printf 'late\n' >"$scratch/selected-scope"
        else
            check_resume frozen FROZEN
            printf 'frozen\n' >"$scratch/selected-scope"
        fi
        python -u -m "$module.analyze" benchmark
        ;;
    primary)
        require_preflight
        fit "$primary" --expanded --encoder "$selected"
        python -u -m "$module.analyze" curves "$primary"
        python -u -m "$module.replay" summarize
        ;;
    sequence)
        require_preflight
        fit "$primary" --expanded --encoder "$selected"
        names=("$primary")
        for id in R32L11 M50L11 R50F11 R50LOW11 R50C11 R50S011 R50G011; do
            if [ "$id" = "$primary" ]; then
                continue
            fi
            case "$id" in
                R32L11) extra=(--mixture real) ;;
                M50L11) extra=(--expanded --mixture mixed) ;;
                R50F11) extra=(--expanded --encoder frozen) ;;
                R50LOW11) extra=(--expanded --resolution-at 0) ;;
                R50C11) extra=(--expanded --clean) ;;
                R50S011) extra=(--expanded --no-scale-loss) ;;
                R50G011) extra=(--expanded --global-geometry) ;;
            esac
            if [ "$selected" = frozen ]; then
                case "$id" in
                    R32L11) id=R32F11 ;;
                    M50L11) id=M50F11 ;;
                esac
            fi
            if fit "$id" --encoder "$selected" "${extra[@]}"; then
                names+=("$id")
                python -u -m "$module.analyze" curves "${names[@]}"
            fi
        done
        python -u -m "$module.replay" summarize
        if [ -e "$scratch/runs/$primary/matched.pt" ]; then
            names[0]="$primary:matched"
        fi
        python -u -m "$module.analyze" transfer "${names[@]}" --historical
        ;;
    extend)
        require_preflight
        test -s "$scratch/$primary.matched"
        workspace="$scratch/runs/$primary"
        if [ ! -e "$workspace/matched.pt" ]; then
            ln "$workspace/latest.pt" "$workspace/matched.pt"
        fi
        run "$primary" "${common[@]}" --stop-at 384 --expanded --encoder "$selected" --resume
        python -u -m "$module.analyze" curves "$primary" --label duration
        python -u -m "$module.replay" summarize
        python -u -m "$module.analyze" transfer "$primary:matched" "$primary" --historical --label duration
        ;;
    *)
        printf 'Usage: %s {snapshot|preflight|primary|sequence|extend}\n' "$0" >&2
        exit 2
        ;;
esac
