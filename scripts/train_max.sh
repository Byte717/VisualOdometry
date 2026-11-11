#!/usr/bin/env bash
# Run DepthModelMax V2 training in the foreground on $MAX_GPUS GPUs.
#   RUN=teacher_v2 scripts/train_max.sh                 # new run (refuses to overwrite)
#   RUN=teacher_v2 scripts/train_max.sh --resume
#   RUN=teacher_v2 scripts/train_max.sh --hours 36 --ablation direct_ratio
# Extra arguments go to depthModelMax.v2.train. If $MAX_RUNS/profile/recommended.json
# exists (scripts/profile_max.sh) it supplies defaults; explicit arguments win.
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"
activate_venv
private_dir "$MAX_RUNS"; private_dir "$RUN_DIR"; private_dir "$RUN_DIR/logs"

exec 9>"$RUN_DIR/.lock"
flock -n 9 || die "run $RUN is already active (lock $RUN_DIR/.lock)"
[[ -z "$(run_pids)" ]] || die "trainer processes for $RUN_DIR already exist: $(run_pids | tr '\n' ' ')"
rm -f "$RUN_DIR/STOP"   # a stale stop request must not end the new process

args=(--run-dir "$RUN_DIR" --data-root "$MAX_DATA")
recommended="${MAX_CONFIG:-$MAX_RUNS/profile/recommended.json}"
[[ -f "$recommended" ]] && args+=(--config "$recommended")
log="$RUN_DIR/logs/train-$(date +%Y%m%d-%H%M%S).log"
ln -sfn "$(basename "$log")" "$RUN_DIR/logs/current.log"
info "run $RUN -> $RUN_DIR, log $log"
cd "$MAX_REPO"
set +e
torchrun --standalone --nnodes 1 --nproc-per-node "$MAX_GPUS" -m depthModelMax.v2.train "${args[@]}" "$@" 2>&1 | tee -a "$log"
code=${PIPESTATUS[0]}
info "trainer exited with code $code"
exit "$code"
