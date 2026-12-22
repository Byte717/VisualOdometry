#!/bin/bash
# Launch the fixed-resolution local comparison after the ordinary 1728-token run exits.
set -euo pipefail

repo="$(git rev-parse --show-toplevel)"
cd "$repo"
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1
path=research_reset/architecture_v1/s10
scratch=DepthModelMax_Research/.scratch/research_reset_s10
export HF_HOME="$repo/$scratch/hf" TORCH_HOME="$repo/$scratch/torch"
export MPLCONFIGDIR="$repo/$scratch/mpl"
export RR_S10_SOURCE="$scratch/matched-source.tar"

test -s "$scratch/runs/O1728/done.json"
test ! -e "$RR_S10_SOURCE"
tar -cf "$RR_S10_SOURCE" "$path/"*.py "$path/"{cohort_plan.json,dataset_manifest.json,PROTOCOL.md,run_matched.sh} \
    research_reset/architecture_v1/s9/{__init__,data,experiment,external,fresh,screen}.py

run() {
    local name=$1
    shift
    local status=0
    {
        printf 'Command: python -m research_reset.architecture_v1.s10.train %s %s\n' "$name" "$*"
        sysctl vm.swapusage
        memory_pressure -Q
    } > "$scratch/$name.log"
    python -u -m research_reset.architecture_v1.s10.train "$name" "$@" 2>&1 | tee -a "$scratch/$name.log" || status=$?
    {
        printf 'Exit status: %s\n' "$status"
        sysctl vm.swapusage
        memory_pressure -Q
    } >> "$scratch/$name.log"
    return "$status"
}

run O1200 --tokens 1200 --steps 320 --seconds 1650
run C1200 --tokens 1200 --steps 320 --seconds 1650 --arm clean
run R1200 --tokens 1200 --steps 320 --seconds 1650 --arm relation
run CORE1200 --tokens 1200 --steps 160 --seconds 950 --subset core

curves=( O1728 O1200 C1200 R1200 CORE1200 )
if run SYNFULL --tokens 1200 --steps 2 --seconds 180 --encoder full --synthetic; then
    if run FULL1200 --tokens 1200 --steps 64 --seconds 1400 --encoder full; then
        curves+=( FULL1200 )
    fi
fi
python -u -m research_reset.architecture_v1.s10.score curve "${curves[@]}" 2>&1 | tee "$scratch/CURVE01.log"

variants=( O1200:0 O1200:320 C1200:320 R1200:320 O1200:160 CORE1200:160 O1728:320 )
scored=()
for variant in "${variants[@]}"; do
    scored+=( "$variant:1728" "$variant:3600" )
done

for split in dev external; do
    python -u -m research_reset.architecture_v1.s10.score infer --split "$split" "${variants[@]}" \
        2>&1 | tee "$scratch/EVAL_${split}.log"
    python -u -m research_reset.architecture_v1.s10.score paired --split "$split" "${scored[@]}"
done
python -u -m research_reset.architecture_v1.s10.summarize "${curves[@]}"
