"""HYB221 as an ordinary trainable MoGeModel, the MoGe-2 teachers, and the tensor package format.

A package is a flat {name: tensor} file without the 20 shared names, plus a build.json with the model config, the
matrix layout and the shared names. The sharing must be rebuilt before loading, otherwise an untied model of 304 M
parameters could be trained by mistake; check_student guards against that.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from research_reset.hyb_gpu import config as C
from research_reset.models import moge_adapter as MA
from research_reset.vodepth import tying as T

PACKAGE_NAME, BUILD_NAME = 'hyb221.pt', 'build.json'


def _moge_class():
    from research_reset.training import compat
    compat.install()
    from moge.model.v2 import MoGeModel
    return MoGeModel


def _plain(model: nn.Module) -> nn.Module:
    """The model inside an AveragedModel or DDP wrapper."""
    return model.module if isinstance(getattr(model, 'module', None), nn.Module) else model


def aliases(model: nn.Module) -> Dict[str, str]:
    """{repeated name: first name} over parameters and buffers that are the same object."""
    model, out = _plain(model), {}
    for named in (model.named_parameters, model.named_buffers):
        first = {}
        for name, value in named(remove_duplicate=False):
            if first.setdefault(id(value), name) != name:
                out[name] = first[id(value)]
    return dict(sorted(out.items()))


def restore_layout(model: nn.Module, layout: list) -> None:
    """Replace the backbone matrices by the tied, narrowed and composed ones of build.json (values uninitialised)."""
    blocks = model.encoder.backbone.blocks
    if len(blocks) != len(layout):
        raise ValueError('backbone depth disagrees with the package layout')
    shared = {}
    for block, entry in zip(blocks, layout):
        for name, spec in entry['linears'].items():
            parent, attribute = name.split('.')
            owner = getattr(block, parent)
            d_out, d_in = spec['shape']
            if spec['kind'] == 'dense':
                old = getattr(owner, attribute)
                if list(old.weight.shape) == spec['shape'] and (old.bias is not None) == spec['bias']:
                    continue
                new = nn.Linear(d_in, d_out, bias=spec['bias'])
            elif spec['kind'] == 'tied':
                weight = shared.setdefault(spec['weight'], nn.Parameter(torch.empty(d_out, d_in)))
                if list(weight.shape) != spec['shape']:
                    raise ValueError(f'incompatible shared weight shape: {spec["weight"]}')
                r = spec['rank']
                new = T.TiedLinear(weight, torch.empty(d_out) if spec['bias'] else None,
                                   torch.empty(r, d_in) if r else None, torch.empty(d_out, r) if r else None)
                new.scale = spec['scale']
            else:
                raise ValueError(f'unsupported matrix kind: {spec["kind"]}')
            setattr(owner, attribute, new)
        if entry['composed'] is not None:
            m = block.mlp
            block.mlp = T.ComposedMLP(m.fc1, m.act, m.fc2, m.drop, **entry['composed'])


def check_student(model: nn.Module) -> None:
    """Raise unless the model (or the one inside an EMA wrapper) has HYB221's parameter count and shared matrices."""
    model = _plain(model)
    want = json.loads(C.BUILD_JSON.read_text())['aliases']
    got = aliases(model)
    n = sum(p.numel() for p in model.parameters())
    if len(want) != C.SHARED or got != want:
        raise AssertionError(f'shared matrices differ from HYB221: {len(got)} shared names, expected {C.SHARED}')
    if n != C.PARAMS:
        raise AssertionError(f'{n:,} unique parameters, expected {C.PARAMS:,}')


def build_student(device='cpu', package: Optional[Path] = None) -> Tuple[nn.Module, dict]:
    """HYB221 in fp32 and eval mode, everything trainable except the unused mask_token.

    package: None for the frozen HYB221, else a file or folder written by export_package."""
    if package is None:
        path, manifest = C.PKG, C.BUILD_JSON
    else:
        path = Path(package)
        path = path / PACKAGE_NAME if path.is_dir() else path
        manifest = path.with_name(BUILD_NAME)
    meta = json.loads(manifest.read_text())
    sha = MA.sha256_file(path)
    if sha != meta['weights_sha256'] or (package is None and sha != C.PKG_SHA256):
        raise ValueError(f'{path}: SHA-256 {sha} is not the recorded one')
    model = _moge_class()(**meta['config'])
    restore_layout(model, meta['layout'])
    check_student(model)
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if set(state) & set(meta['aliases']):
        raise ValueError('the package holds names that should be shared')
    state = {**state, **{name: state[first] for name, first in meta['aliases'].items()}}
    model.load_state_dict(state, strict=True)
    del state
    model.encoder.backbone.mask_token.requires_grad_(False)
    model.to(device).eval()
    check_student(model)
    return model, meta


def load_teacher(name: str = 'vitl', device='cpu') -> nn.Module:
    """MoGe-2 ViT-L or ViT-B: fp32, eval mode, no gradients."""
    path = C.WEIGHTS[name]
    sha = MA.sha256_file(path)
    if sha != C.WEIGHTS_SHA256[name]:
        raise ValueError(f'{path}: SHA-256 {sha} is not the recorded one')
    blob = torch.load(path, map_location='cpu', weights_only=True)
    model = _moge_class()(**blob['model_config'])
    model.load_state_dict(blob['model'], strict=True)
    return model.to(device).eval().requires_grad_(False)


def export_package(model: nn.Module, out_dir) -> Path:
    """Write out_dir/hyb221.pt and out_dir/build.json (about 1 GB); build_student(package=out_dir) loads them."""
    model = _plain(model)
    check_student(model)
    base = json.loads(C.BUILD_JSON.read_text())
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k not in base['aliases']}
    bad = [k for k, v in state.items() if v.dtype != torch.float32 or not torch.isfinite(v).all()]
    if bad:
        raise ValueError(f'not finite fp32: {bad[:5]}')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / PACKAGE_NAME
    part = path.with_suffix('.pt.part')
    with part.open('wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    meta = {k: base[k] for k in ('config', 'layout', 'aliases')}
    meta.update(status='complete', params=C.PARAMS, weights_bytes=part.stat().st_size,
                weights_sha256=MA.sha256_file(part), trained_from_sha256=C.PKG_SHA256)
    os.replace(part, path)
    part = out / (BUILD_NAME + '.part')
    part.write_text(json.dumps(meta, indent=1) + '\n')
    os.replace(part, out / BUILD_NAME)
    return path
