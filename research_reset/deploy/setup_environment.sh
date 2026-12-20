#!/usr/bin/env bash
# Reproducible environment: Python 3.10 venv, torch 2.8.0 + torchvision 0.23.0 (PyTorch index, CUDA tag $CUDA_TAG), pinned dependency lock, the `pipeline` package at the commit pinned by
# upstream MoGe, vendored MoGe/utils3d sources (verified), and the MoGe-2 ViT-B weights (sha256-verified).  Idempotent: re-running does nothing when the marker matches.
#   usage: setup_environment.sh [--cpu] [--no-weights]    (--cpu: CPU wheels, no weights: for the data-staging box)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
NO_WEIGHTS=0
for a in "$@"; do case "$a" in --cpu) export CUDA_TAG=cpu;; --no-weights) NO_WEIGHTS=1;; esac; done
MARK="$RR_VENV/.setup_$(cat "$DEPLOY_DIR/requirements-lock.txt" | sha256sum | cut -c1-12)_${CUDA_TAG}"
if [ -f "$MARK" ] && { [ -f "$RR_CKPT_VITB" ] || [ "$NO_WEIGHTS" = 1 ] || [ "$CUDA_TAG" = cpu ]; }; then log "environment already set up ($MARK)"; exit 0; fi
{
log "python: $($PYTHON_BIN --version 2>&1)  (required: 3.10.x)"
$PYTHON_BIN -c 'import sys; assert sys.version_info[:2]==(3,10), sys.version' || { echo "need Python 3.10 (set PYTHON_BIN)"; exit 2; }
[ -x "$RR_VENV/bin/python" ] || $PYTHON_BIN -m venv "$RR_VENV"
py -m pip install -q --upgrade pip
IDX="https://download.pytorch.org/whl/$CUDA_TAG"
log "torch 2.8.0 / torchvision 0.23.0 from $IDX"
py -m pip install -q torch==2.8.0 torchvision==0.23.0 --index-url "$IDX"
log "pinned dependency lock"
py -m pip install -q -r "$DEPLOY_DIR/requirements-lock.txt"
log "pipeline package (commit pinned by upstream MoGe)"
py -m pip install -q "git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4"
log "verify vendored third-party sources against third_party/THIRD_PARTY.json"
py "$DEPLOY_DIR/verify_third_party.py"
if [ "${CUDA_TAG}" != cpu ] && [ "$NO_WEIGHTS" = 0 ]; then
  if [ ! -f "$RR_CKPT_VITB" ]; then
    mkdir -p "$(dirname "$RR_CKPT_VITB")"
    log "downloading MoGe-2 ViT-B weights (419 MB, CC BY-NC-SA 4.0, resumable) from the official microsoft/moge-2-vitb-normal repository"
    curl -L -C - --fail --retry 5 -o "$RR_CKPT_VITB.part" "https://huggingface.co/microsoft/moge-2-vitb-normal/resolve/main/model.pt"
    mv "$RR_CKPT_VITB.part" "$RR_CKPT_VITB"
  fi
  want=$(grep ' moge-2-vitb-normal/model.pt' "$DEPLOY_DIR/checksums.txt" | cut -d' ' -f1); have=$(sha256sum "$RR_CKPT_VITB" | cut -d' ' -f1)
  [ "$want" = "$have" ] || { echo "weights checksum mismatch ($have != $want); removing"; rm -f "$RR_CKPT_VITB"; exit 3; }
  log "weights OK ($have)"
fi
py -m pip freeze > "$RR_VENV/pip_freeze.txt"
touch "$MARK"
log "environment ready; freeze saved to $RR_VENV/pip_freeze.txt"
} 2>&1 | tee -a "$LOGDIR/$(ts)_setup_environment.log"
exit "${PIPESTATUS[0]}"
