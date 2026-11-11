#!/usr/bin/env bash
# Create a private Python environment for DepthModelMax V2 and check privacy/storage.
# Does not use sudo, the system site-packages, or any existing environment.
#   scripts/setup_max.sh            # create/update $MAX_VENV
#   TORCH_CUDA=cu126 scripts/setup_max.sh
source "$(dirname "${BASH_SOURCE[0]}")/max_env.sh"

TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
TORCH_CUDA="${TORCH_CUDA:-cu128}"   # driver 570 supports CUDA 12.8
PYTHON="${PYTHON:-python3}"

info "private directories under $MAX_HOME"
for d in "$MAX_HOME" "$MAX_DATA" "$MAX_RUNS" "$HF_HOME" "$TORCH_HOME"; do private_dir "$d"; done

info "privacy checks"
home_mode=$(stat -c '%a' "$HOME"); echo "  $HOME mode $home_mode owner $(stat -c '%U' "$HOME")"
[[ "${home_mode: -2}" == "00" ]] || echo "  WARNING: your home directory is accessible to group/others (mode $home_mode). Files under $MAX_HOME are still 700, but consider: chmod 700 \"$HOME\""
repo_mode=$(stat -c '%a' "$MAX_REPO"); echo "  repo $MAX_REPO mode $repo_mode"
[[ "${repo_mode: -2}" == "00" ]] || echo "  WARNING: the code checkout is group/other accessible; to keep it private: chmod -R go-rwx \"$MAX_REPO\""
if command -v getfacl >/dev/null; then
  for d in "$HOME" "$MAX_HOME" "$MAX_REPO"; do
    extra=$(getfacl -cp "$d" 2>/dev/null | grep -vE '^(user::|group::|other::|mask::|$)' || true)
    [[ -z "$extra" ]] || { echo "  WARNING: extra ACL entries on $d:"; echo "$extra" | sed 's/^/    /'; }
  done
else
  echo "  getfacl not installed; ACLs not checked (NFS/NAS servers can also enforce their own ACLs)"
fi
if git -C "$MAX_REPO" remote -v 2>/dev/null | grep -qE '://[^/ ]+@'; then
  echo "  WARNING: a git remote URL embeds credentials; replace it with an SSH or credential-helper URL"
fi

info "storage (filesystem free space is not your quota)"
df -h "$MAX_HOME" | sed 's/^/  /'
if command -v quota >/dev/null; then quota -s 2>/dev/null | sed 's/^/  /' || echo "  quota: no quota information"; else echo "  quota command not available; ask the administrators for your NAS quota"; fi

info "long-running process policy"
if command -v loginctl >/dev/null; then
  echo "  linger: $(loginctl show-user "$USER" -p Linger 2>/dev/null || echo unknown)"
  grep -hE '^\s*KillUserProcesses' /etc/systemd/logind.conf /etc/systemd/logind.conf.d/*.conf 2>/dev/null | sed 's/^/  logind: /' || true
  echo "  If KillUserProcesses=yes and Linger=no, tmux sessions may be killed when you log out;"
  echo "  ask an administrator to enable lingering for your account (loginctl enable-linger needs their approval)."
fi

info "Python environment at $MAX_VENV"
if [[ ! -x "$MAX_VENV/bin/python" ]]; then "$PYTHON" -m venv "$MAX_VENV"; fi
activate_venv
python -m pip install --upgrade pip wheel
python -m pip install "torch==$TORCH_VERSION" --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
python -m pip install -r "$MAX_REPO/scripts/requirements-max.txt"
python - <<'EOF'
import torch, timm
print(f'  torch {torch.__version__} cuda {torch.version.cuda} available={torch.cuda.is_available()} gpus={torch.cuda.device_count()} timm {timm.__version__}')
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'  gpu {i}: {p.name} {p.total_memory / 2**30:.1f} GiB bf16={torch.cuda.is_bf16_supported()}')
EOF
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | sed 's/^/  /'
command -v nvidia-smi >/dev/null && nvidia-smi topo -m 2>/dev/null | sed 's/^/  /' | head -6
command -v tmux >/dev/null || echo "  WARNING: tmux not found; launch_max.sh needs it"
info "done. Next: scripts/prepare_max_data.sh"
