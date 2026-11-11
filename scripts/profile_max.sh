#!/usr/bin/env bash
# Measure candidate backbones/batch sizes on this machine and write $MAX_RUNS/profile/recommended.json,
# which train_max.sh then uses as defaults. Takes roughly 10-30 minutes; GPUs must be idle.
#   scripts/profile_max.sh [--hours 40] [--two-gpu] [--only giant,large]
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"
activate_venv
private_dir "$MAX_RUNS/profile"
command -v nvidia-smi >/dev/null && nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
cd "$MAX_REPO"
python -m depthModelMax.v2.profile --out "$MAX_RUNS/profile" "$@" 2>&1 | tee "$MAX_RUNS/profile/profile-$(date +%Y%m%d-%H%M%S).log"
