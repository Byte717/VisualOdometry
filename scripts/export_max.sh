#!/usr/bin/env bash
# Export a portable inference checkpoint (fp16 by default) and print the copy command.
#   RUN=teacher_v2 scripts/export_max.sh [--source best|latest] [--dtype fp16|bf16|fp32]
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"
activate_venv
cd "$MAX_REPO"
out=$(python -m depthModelMax.v2.export --run-dir "$RUN_DIR" "$@" | tee /dev/stderr | sed -n 's/^exported \(.*\.pt\) (.*/\1/p')
[[ -n "$out" ]] || die "export failed"
host="${MAX_SSH_HOST:-<ssh-host-alias>}"
echo
echo "Copy to your Mac/PC (run there, not here):"
echo "  rsync -avP $host:'$out' $host:'${out%.pt}.json' ./"
echo "Then verify: shasum -a 256 $(basename "$out")   # compare with the .json sha256"
