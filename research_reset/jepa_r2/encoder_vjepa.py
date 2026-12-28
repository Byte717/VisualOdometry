"""V-JEPA 2.1 ViT-B/16 (distilled from ViT-G) as a still-image encoder with the interface of model.Encoder.

    python -m research_reset.jepa_r2.encoder_vjepa        # once per machine: code, timm/einops, EMA-encoder weights

Code: github.com/facebookresearch/vjepa2 (MIT), cloned into scratch and never committed.  The repository states no separate
licence for the weights.  The checkpoint is 1.66 GB (online encoder, EMA copy, predictor, optimiser), so only the tensors
of `ema_encoder` - the key src/hub/backbones.py loads for the 2.1 models - are fetched, with HTTP range requests.

Image path: a still goes in as (B, 3, 1, H, W).  One frame selects the 2-D tokenizer `patch_embed_img` and adds
`img_mod_embed`; frames are not repeated into a clip.  The expected normalisation is ImageNet's
(app/vjepa_2_1/transforms.py), the same as the trainer's, so there is no conversion.

The grid is DINOv2's: 210 x 280 images are resized to 240 x 320, giving 15 x 20 tokens.  `patch` is 16, the pixel size of a
token after that resize, so take the grid from the output, not from H // patch.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from research_reset.jepa_r2 import config

CODE_URL = 'https://github.com/facebookresearch/vjepa2'
CODE_COMMIT = '204698b45b3712590f06245fbfba32d3be539812'
CODE_DIR = config.SCRATCH / 'third_party' / 'vjepa2'
PYDEPS = config.SCRATCH / 'pydeps'
CKPT_URL = 'https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt'
CKPT_BYTES = 1664223428
CKPT_KEY = 'ema_encoder'
WEIGHTS = config.WEIGHTS / 'vjepa21-base' / 'ema_encoder.pt'
TAP_BLOCKS = [2, 5, 8, 11]                  # block indices whose output is returned (depths 3, 6, 9, 12)
VIT_PATCH = 16
SETUP = 'run: python -m research_reset.jepa_r2.encoder_vjepa'


# ------------------------------------------------------------------------------------------------ official code
@contextlib.contextmanager
def official_code():
    """Make the clone importable for the duration.  Its top-level packages are called `src` and `app` and this repository
    has a `src` too, so they are taken out of sys.modules again afterwards."""
    if not (CODE_DIR / 'app' / 'vjepa_2_1').is_dir():
        raise FileNotFoundError(f'V-JEPA code not found at {CODE_DIR}; {SETUP}')
    if str(PYDEPS) not in sys.path:
        sys.path.append(str(PYDEPS))        # last, so it never shadows a package of the environment
    ours = lambda name: name.split('.')[0] in ('src', 'app')
    saved = {name: sys.modules.pop(name) for name in list(sys.modules) if ours(name)}
    sys.path.insert(0, str(CODE_DIR))
    try:
        yield
    finally:
        sys.path.remove(str(CODE_DIR))
        for name in [n for n in sys.modules if ours(n)]:
            del sys.modules[name]
        sys.modules.update(saved)


@functools.lru_cache(maxsize=None)
def _vision_transformer():
    with official_code():
        return importlib.import_module('app.vjepa_2_1.models.vision_transformer')


# ------------------------------------------------------------------------------------------------ encoder
class VJEPAEncoder(nn.Module):
    """forward(images) -> {'layers': 4 x (B, N, C) normalised patch tokens, 'cls': (B, C), 'grid': (h, w)}.

    images are (B, 3, H, W), ImageNet-normalised, H and W multiples of config.PATCH as for DINOv2.  Each tap has the
    model's own LayerNorm for that depth (`norms_block`).  V-JEPA has no class token: 'cls' is the mean of the last tap."""

    patch = config.PATCH                        # trainer pixels per token (15 x 20 on 210 x 280); arms read it, forward() does not

    def __init__(self, pretrained: bool = True):
        super().__init__()
        vt = _vision_transformer()
        # the encoder arguments of src/hub/backbones.py::_make_vjepa2_1_model
        kw = dict(patch_size=VIT_PATCH, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False, wide_SiLU=True,
                  uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)
        if pretrained:
            self.vit = vt.vit_base(**kw)
        else:                                               # tests: tiny random network, no weight file
            self.vit = vt.VisionTransformer(embed_dim=64, depth=12, num_heads=4, mlp_ratio=2, **kw)
        self.vit.out_layers = list(TAP_BLOCKS)              # return the four normalised taps
        self.vit.out_layers_distillation = []               # a second copy of them, used only by their training loss
        if pretrained:
            if not WEIGHTS.exists():
                raise FileNotFoundError(f'V-JEPA weights not found at {WEIGHTS}; {SETUP}')
            self.vit.load_state_dict(checkpoint_state(), strict=True)
        for p in (*self.vit.patch_embed.parameters(), self.vit.video_mod_embed):    # video only, never used for a still
            p.requires_grad_(False)
        self.dim = self.vit.embed_dim
        self.taps = [i + 1 for i in TAP_BLOCKS]

    def forward(self, images: torch.Tensor, patch_mask: Optional[torch.Tensor] = None) -> dict:
        if patch_mask is not None:
            raise NotImplementedError('V-JEPA has no mask token in the encoder; its masking drops tokens')
        h, w = images.shape[-2] // config.PATCH, images.shape[-1] // config.PATCH
        size = (h * VIT_PATCH, w * VIT_PATCH)
        if tuple(images.shape[-2:]) != size:
            images = F.interpolate(images, size=size, mode='bilinear', align_corners=False)
        layers = list(self.vit(images.unsqueeze(2)))        # (B, 3, 1, H, W): the image tokenizer
        return {'layers': layers, 'cls': layers[-1].mean(1), 'grid': (h, w)}


def checkpoint_state() -> dict:
    """The extracted `ema_encoder` tensors, with the wrapper prefixes removed as the official loader does."""
    state = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    return {k.replace('module.', '').replace('backbone.', ''): v for k, v in state.items()}


# ------------------------------------------------------------------------------------------------ one-time setup
def _log(asset: str, n: int, licence: str, dest, **extra) -> None:
    config.SCRATCH.mkdir(parents=True, exist_ok=True)
    row = {'t': time.strftime('%Y-%m-%d %H:%M:%S'), 'asset': asset, 'bytes': n, 'licence': licence, 'dest': str(dest), **extra}
    with open(config.SCRATCH / 'downloads.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')


def _size(path) -> int:
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def fetch_code() -> None:
    if not (CODE_DIR / 'app').is_dir():
        CODE_DIR.mkdir(parents=True, exist_ok=True)
        git = lambda *args: subprocess.run(['git', '-C', str(CODE_DIR), *args], check=True)
        git('init', '-q')
        git('fetch', '-q', '--depth', '1', CODE_URL, CODE_COMMIT)
        git('checkout', '-q', 'FETCH_HEAD')
        _log(f'{CODE_URL} @ {CODE_COMMIT}', _size(CODE_DIR), 'MIT', CODE_DIR, note='bytes on disk after checkout')
    if str(PYDEPS) not in sys.path:
        sys.path.append(str(PYDEPS))
    missing = [spec for name, spec in (('timm', 'timm==1.0.30'), ('einops', 'einops==0.8.2')) if importlib.util.find_spec(name) is None]
    if missing:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-cache-dir', '--target', str(PYDEPS), *missing], check=True)
        sys.path_importer_cache.pop(str(PYDEPS), None)      # the folder did not exist when the path was first looked at
        importlib.invalidate_caches()
        _log('PyPI ' + ' '.join(missing), _size(PYDEPS), 'Apache-2.0 (timm), MIT (einops)', PYDEPS, note='bytes on disk after install')


def _range(a: int, b: int) -> bytes:
    request = urllib.request.Request(CKPT_URL, headers={'Range': f'bytes={a}-{b - 1}'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                if r.status != 206:                         # never fall back to reading the whole file
                    raise RuntimeError(f'server ignored the range request (HTTP {r.status})')
                data = r.read()
            if len(data) == b - a:
                return data
        except OSError:
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)
    raise OSError(f'short read of bytes {a}-{b}')


def fetch_weights() -> None:
    """Download only the `ema_encoder` tensors.  A sparse local file of the checkpoint's size is filled with the zip
    directory, record headers and pickle, so torch.load(weights_only=True) does all the deserialising.  A first load, with
    each storage holding its own record number, tells which records `ema_encoder` uses; only those are then fetched."""
    if WEIGHTS.exists():
        return
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(CKPT_URL, method='HEAD'), timeout=60) as r:
        size = int(r.headers['Content-Length'])
    if size != CKPT_BYTES:
        raise RuntimeError(f'checkpoint size is {size}, expected {CKPT_BYTES}: the file has changed')
    sparse = WEIGHTS.with_suffix('.partial')
    fd = os.open(sparse, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    fetched = []

    def put(a: int, b: int) -> bytes:
        data = _range(a, b)
        os.pwrite(fd, data, a)
        fetched.append(len(data))
        return data

    try:
        os.ftruncate(fd, size)
        put(size - 128 * 1024, size)                        # the zip directory
        with zipfile.ZipFile(sparse) as z:
            infos = z.infolist()

        def header(info):
            n, e = struct.unpack('<HH', put(info.header_offset, info.header_offset + 30)[26:])
            end = info.header_offset + 30 + n + e
            put(info.header_offset, end)
            return info.filename, end

        with ThreadPoolExecutor(16) as pool:
            offset = dict(pool.map(header, infos))
        storages = {}
        for info in infos:
            parts = info.filename.split('/')
            if len(parts) == 3 and parts[1] == 'data':      # a tensor storage: mark it with its number
                storages[int(parts[2])] = info
                if info.file_size >= 4:
                    os.pwrite(fd, struct.pack('<i', int(parts[2])), offset[info.filename])
            else:
                put(offset[info.filename], offset[info.filename] + info.file_size)

        def load() -> dict:
            return torch.load(sparse, map_location='cpu', weights_only=True, mmap=True)[CKPT_KEY]

        first = lambda t: struct.unpack('<i', bytes(t.untyped_storage()[i] for i in range(4)))[0]
        needed = sorted({first(t) for t in load().values()})

        def record(number: int) -> None:
            info = storages[number]
            start = offset[info.filename]
            if zlib.crc32(put(start, start + info.file_size)) != info.CRC:
                raise OSError(f'CRC mismatch in {info.filename}')

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(record, needed))
        torch.save({k: v.clone() for k, v in load().items()}, WEIGHTS.with_suffix('.tmp'))
        WEIGHTS.with_suffix('.tmp').replace(WEIGHTS)
    finally:
        os.close(fd)
        sparse.unlink(missing_ok=True)
    _log(f'{CKPT_URL} [{CKPT_KEY} tensors only, {len(needed)} records by range request]', sum(fetched), 'no licence stated for the weights (code: MIT)',
         WEIGHTS, sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())


def main(argc: int, *argv: str) -> int:
    fetch_code()
    fetch_weights()
    encoder = VJEPAEncoder()
    print(f'{WEIGHTS}: {WEIGHTS.stat().st_size} bytes, {len(checkpoint_state())} tensors loaded, '
          f'{sum(p.numel() for p in encoder.parameters() if p.requires_grad)} parameters used for stills')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
