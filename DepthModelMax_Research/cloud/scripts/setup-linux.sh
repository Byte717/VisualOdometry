#!/usr/bin/env bash
set -euo pipefail
[[ $(uname -s) == Linux ]] || { echo 'Use an allocated Linux CUDA server.' >&2; exit 2; }
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
venv=${MAX_VENV:-$root/cloud/.venv}
python3.10 -m venv "$venv"
"$venv/bin/python" -m pip install 'torch==2.9.1' 'torchvision==0.24.1' --index-url https://download.pytorch.org/whl/cu128
"$venv/bin/python" -m pip install --no-deps -r "$root/cloud/environment/requirements-core.txt"
CUDA_VISIBLE_DEVICES='' "$venv/bin/python" -c 'import cv2, h5py, torch; from moge.model.v2 import MoGeModel; print(torch.__version__, torch.version.cuda)'
