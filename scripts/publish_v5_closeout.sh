#!/usr/bin/env bash
set -euo pipefail

out=$(realpath -- "$1")
deployment=$(realpath -- "$2")
package=$3
shift 3
cd "$deployment"
export PYTHONPATH="$deployment${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
python="${MAX_VENV:-${MAX_HOME:-$HOME/vo_max}/venv-cu128}/bin/python"
recovery="${MAX_RUNS:-${MAX_HOME:-$HOME/vo_max}/runs}/_v5_recovery"

while [[ ! -s $out/summary.json || ! -s $out/gpu_work_finished.json ]]; do
    sleep 10
done

"$python" "$out/closeout/report_v5_closeout.py" "$out" --historical "$recovery"
"$python" "$out/closeout/package_v5_continuation.py" "$out" "$package" "$@"
printf '%s\n' "$(date -Is)" >"$out/closeout/publication_finished.txt"
