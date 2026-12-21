"""Frozen MoGe-2 ViT-L pass: encoder features (fp16) and untouched outputs per token count. No GT enters the model.

Usage: python -m research_reset.architecture_v1.s7.cache run [tokens ...]   (resumable, skips finished frames)
       python -m research_reset.architecture_v1.s7.cache parity               (fp16 feature cache vs fp32 decode)
"""
from __future__ import annotations

import json
import resource
import subprocess
import time

import numpy as np
import torch

from . import assets
from .assets import CACHE, DATA, HERE, footprint
from research_reset.training import compat

compat.install()
from research_reset.models import moge_adapter as ma  # noqa: E402

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
EVAL_ROLES = ('dev', 's6_dev', 'sun')
TOKENS = {3600: None, 1728: None, 1200: EVAL_ROLES}      # None = all roles


def frames():
    return [json.loads(line) for line in (HERE/'frames.jsonl').read_text().splitlines()]


def sample(fid):
    z = np.load(DATA/f'{fid}.npz')
    rgb = torch.from_numpy(z['rgb']) if 'rgb' in z.files else None    # removed by `compact` once all passes exist
    return rgb, torch.from_numpy(z['depth']), torch.from_numpy(z['k'])


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)


def model():
    m, _ = ma.load_moge2('moge2_vitl', DEVICE)
    return m.requires_grad_(False).eval()


def outputs(m, enc):
    out = ma.decode(m, enc)
    r = ma.recover_depth(out['points'], out['mask'], out['log_scale'])
    return dict(z_rel=r['z_rel'][0].float().cpu(), valid=(r['valid'][0] & torch.isfinite(r['z_rel'][0])).cpu(),
                log_scale=out['log_scale'][0].float().cpu())


def log(kind, **data):
    row = dict(event=kind, t=time.time(), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               mps=torch.mps.driver_allocated_memory() if DEVICE == 'mps' else 0, **data)
    print(json.dumps(row), flush=True)
    if row['mps'] > 12_500_000_000:
        raise RuntimeError('MPS memory limit')


@torch.no_grad()
def run(tokens):
    m = model()
    log('start', revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), device=DEVICE,
        tokens=tokens, torch=torch.__version__)
    rows = frames()
    for n in tokens:
        t0 = time.time()
        todo = [r for r in rows if TOKENS[n] is None or r['role'] in TOKENS[n]]
        for j, r in enumerate(todo):
            fpath, opath = CACHE/f't{n}'/f"{r['id']}.pt", CACHE/f'o{n}'/f"{r['id']}.pt"
            if opath.exists() and (TOKENS[n] is not None or fpath.exists()):
                continue
            rgb, depth, _ = sample(r['id'])
            enc = ma.encode(m, rgb[None].to(DEVICE).float()/255., n)
            enc['image_hw'] = tuple(depth.shape)
            o = outputs(m, enc)
            if not o['valid'].any():
                raise ValueError(f"No valid prediction {r['id']}")
            if TOKENS[n] is None:
                save(fpath, dict(features=enc['features'][0].half().cpu(), cls=enc['cls'][0].float().cpu(),
                                 base_h=enc['base_h'], base_w=enc['base_w']))
            save(opath, o)
            if j % 50 == 0:
                log('progress', tokens=n, j=j, of=len(todo), seconds=time.time()-t0, scratch=footprint())
        log('cached', tokens=n, frames=len(todo), seconds=time.time()-t0)


@torch.no_grad()
def parity(count=8):
    """Decode from the fp16 cache vs the fp32 encoder output on identical inputs (the trained arms read the cache)."""
    m = model()
    worst = {}
    for r in [r for r in frames() if r['role'] == 'dev'][:count]:
        for n in (3600, 1728):
            c = load(CACHE/f't{n}'/f"{r['id']}.pt", DEVICE)
            ref = load(CACHE/f'o{n}'/f"{r['id']}.pt")
            depth = sample(r['id'])[1]
            enc = dict(features=c['features'].float()[None], cls=c['cls'][None], base_h=c['base_h'], base_w=c['base_w'],
                       image_hw=tuple(depth.shape))
            o = outputs(m, enc)
            both = o['valid'] & ref['valid']
            rel = ((o['z_rel']*o['log_scale'].exp())[both]/(ref['z_rel']*ref['log_scale'].exp())[both]-1).abs().max().item()
            flips = (o['valid'] != ref['valid']).float().mean().item()
            prev = worst.get(n, (0., 0.))
            worst[n] = (max(prev[0], rel), max(prev[1], flips))
    log('parity', worst={str(k): v for k, v in worst.items()})


def compact():
    """Free ~2.5 GB under the disk cap: drop the 896-px RGB once every encoder pass is cached (re-fetchable by manifest)."""
    import hashlib
    freed = 0
    for r in frames():
        path = DATA/f"{r['id']}.npz"
        z = np.load(path)
        if 'rgb' not in z.files:
            continue
        need = [CACHE/f't{n}'/f"{r['id']}.pt" for n in (3600, 1728)]+[CACHE/f'o{n}'/f"{r['id']}.pt" for n in (3600, 1728)]
        if r['role'] in EVAL_ROLES:
            need.append(CACHE/'o1200'/f"{r['id']}.pt")
        if not all(p.exists() for p in need):
            raise FileNotFoundError(f"Incomplete cache for {r['id']}")
        depth, k = z['depth'], z['k']
        if hashlib.sha256(depth.tobytes()).hexdigest() != r['z_sha256']:
            raise ValueError(f"Label digest changed {r['id']}")
        before = path.stat().st_size
        tmp = path.with_suffix('.part.npz')
        np.savez(tmp, depth=depth, k=k, rgb_sha256_896=hashlib.sha256(z['rgb'].tobytes()).hexdigest())
        tmp.replace(path)
        freed += before-path.stat().st_size
    log('compacted', freed=freed, scratch=footprint())


def main(argc: int, *argv: str) -> int:
    if argv[1] == 'compact':
        compact()
    elif argv[1] == 'run':
        run([int(x) for x in argv[2:]] or list(TOKENS))
    elif argv[1] == 'parity':
        parity()
    else:
        raise ValueError(argv[1])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
