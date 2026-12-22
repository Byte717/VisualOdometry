#!/bin/bash
# Serial local benchmark only; training configurations are selected afterwards.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
scratch=DepthModelMax_Research/.scratch/research_reset_s11
export RR_S11_SOURCE="$scratch/benchmark-source.tar"
test -s "$scratch/runs/SYN11/done.json"
tar -cf "$RR_S11_SOURCE" research_reset/architecture_v1/s11/*.py research_reset/architecture_v1/s11/benchmark.sh \
    research_reset/architecture_v1/s10/{__init__,train,acquire,supervision}.py

bench() {
    local run=$1 status=0
    shift
    python -u -m research_reset.architecture_v1.s11.train "$run" --bench --steps 8 --seconds 220 \
        --low-tokens 1200 "$@" 2>&1 | tee "$scratch/$run.log" || status=$?
    printf '%s\n' "$status" >"$scratch/$run.exit"
    return "$status"
}

bench B11_F1 --accum 1 --encoder frozen
bench B11_F2 --accum 2 --encoder frozen
bench B11_L2 --accum 2 --encoder late --unfreeze-at 0
bench B11_L2CK --accum 2 --encoder late --unfreeze-at 0 --checkpointing || true
bench B11_L2BF --accum 2 --encoder late --unfreeze-at 0 --bf16 || true
bench B11_E2E --accum 2 --encoder full --unfreeze-at 0 || true
