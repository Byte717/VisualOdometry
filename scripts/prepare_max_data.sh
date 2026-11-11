#!/usr/bin/env bash
# Download/validate datasets into $MAX_DATA, reusing every valid cache. Safe to rerun.
#   scripts/prepare_max_data.sh                                  # NYU + DIODE val (~3.2 GB)
#   scripts/prepare_max_data.sh --datasets diode --diode-train --max-download-gb 90
#   scripts/prepare_max_data.sh --datasets hypersim --hypersim-scenes 40
#   scripts/prepare_max_data.sh --datasets vkitti2 --max-download-gb 10
#   scripts/prepare_max_data.sh --report
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"
activate_venv
private_dir "$MAX_DATA"
exec 8>"$MAX_DATA/.prepare.lock"
flock -n 8 || die "another prepare_max_data.sh is running for $MAX_DATA"
info "data root $MAX_DATA ($(df -h --output=avail "$MAX_DATA" | tail -1 | tr -d ' ') free on the filesystem; check your quota)"
cd "$MAX_REPO"
python -m depthModelMax.v2.data.prepare --data-root "$MAX_DATA" "$@"
