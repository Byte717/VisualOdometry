#!/bin/zsh
set -euo pipefail
cd -- "${0:A:h}/../.."
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/research_pmcn/.plot-cache"
exec python -u -m research_pmcn.continuation.scheduler "$@"
