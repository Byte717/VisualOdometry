"""Offline feature and untouched prediction pass. All GT remains outside model.forward."""
from __future__ import annotations

import gc
import hashlib
import json
import resource
import shutil
import subprocess
import time

import numpy as np
import torch

from .assets import setup, HERE, TEMP
from .cohort import MANIFEST, PLAN, readers, split
from ..local import ma, load, params
from ..model import Architecture
from ..scenes import render
from depthModelMax.v5.config import code_identity
from research_reset.data import interface as di
from research_reset.prep.common import Item, v6_locked
from research_reset.training.moge_format import normalized_intrinsics

DEVICE = 'mps'
CACHE = TEMP/'features'
PRED = TEMP/'predictions'
LOW, HIGH, MATCH = 432, 1728, 2592
SEED = 61


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path.with_suffix('.part'))
    path.with_suffix('.part').replace(path)


def read(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)


def rows():
    result = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    groups = {(r['dataset'], r['scene']): r for r in json.loads(PLAN.read_text())}
    for r in result:
        name, sc = r['dataset'], r['scene']
        g = groups[name, sc]
        if (r['subset'] != split(name, sc) or r['subset'] != g['subset']
                or v6_locked(name, sc, r['info'].get('video')) or g['info'].get('video') != r['info'].get('video')):
            raise ValueError('Manifest/partition mismatch')
    return result


def event(kind, **values):
    memory = torch.mps.driver_allocated_memory()
    print(json.dumps(dict(event=kind, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          mps=memory, **values), allow_nan=False), flush=True)
    if memory > 12_000_000_000 or shutil.disk_usage(TEMP).free < 12_000_000_000:
        raise RuntimeError('Resource stop')


def init(argv):
    setup()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    event('start', argv=argv, revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
          code_identity=code_identity(), device=DEVICE, torch=torch.__version__, precision='fp32', setup_seed=SEED,
          frames=ma.sha256_file(MANIFEST) if MANIFEST.exists() else None,
          weights={k: ma.sha256_file(p) for k, p in ma.CHECKPOINTS.items()})


def release():
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()


def smoke(source):
    base = load('vitb', DEVICE)
    rgb = render(91, 288, 384)['image'].to(DEVICE)
    model = Architecture(base, 'attention', source=source).to(DEVICE).eval()
    reference = base.infer(rgb[0], LOW, apply_mask=False, use_fp16=False)
    actual = model.infer(rgb[0], LOW, apply_mask=False, use_fp16=False)
    assert torch.equal(actual['depth'], reference['depth'])
    enc = model.cache(rgb, LOW)
    assert enc['dense'].shape == (1, 1024, 36, 48) and enc['dense'].isfinite().all()
    # Force both routes off zero for a sensitivity/gradient check, never use this model to rank.
    with torch.no_grad():
        for layer in (model.adapter.geometry, model.adapter.scale, model.adapter.detail):
            layer.weight.normal_(std=.002)
    model.enable_gradient_checkpointing()
    out = model.train().forward_features(enc)
    (out['points'].abs().mean()+out['metric_scale'].log().mean()).backward()
    grads = [p.grad.norm().item() for p in model.adapter.parameters()]
    assert min(grads) > 0 and np.isfinite(grads).all()
    pred = model.eval().infer(rgb[0], LOW, apply_mask=False, use_fp16=False)
    delta = (pred['depth']-reference['depth']).abs().mean().item()
    assert np.isfinite(delta) and delta > 0
    event('verified', source=source, **params(model), shape=list(enc['dense'].shape),
          min_grad=min(grads), max_grad=max(grads), initial_max_depth_difference=0., changed_depth=delta)


def inputs(sample):
    """Keep the field of view. Rasterize sparse samples by minimum depth, never fill holes."""
    h, w = sample.hw
    dims = lambda size: (round(h*size/max(h, w)), round(w*size/max(h, w)))
    rgb = di.resize(sample, *dims(896)).rgb
    s = di.resize(sample, *dims(384))
    if s.dataset == 'Argoverse2':
        nh, nw = s.hw
        y, x = np.nonzero(sample.valid)
        z = np.full((nh, nw), np.inf, np.float32)
        np.minimum.at(z, (((y+.5)*nh/h).astype(int), ((x+.5)*nw/w).astype(int)), sample.depth[y, x])
        depth = torch.from_numpy(z)
    else:
        depth = torch.from_numpy(np.where(s.valid, s.depth, np.inf))
    k = torch.from_numpy(normalized_intrinsics(s.K, *s.hw))
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).contiguous(), depth, k


def prepare(items):
    ds = readers()
    seen = set()
    with (TEMP/'audit.jsonl').open('w') as f:
        for i, r in enumerate(items):
            s, _ = ds[r['dataset']].load(Item(r['dataset'], r['scene'], r['frame'], r['info']))
            rgb, depth, k = inputs(s)
            sha = hashlib.sha256(s.rgb.tobytes()).hexdigest()
            if sha in seen or depth.isfinite().sum() < 50:
                raise ValueError(f'Duplicate or insufficient label: {i}')
            seen.add(sha)
            print(json.dumps(dict(index=i, id=s.sample_id, scene=s.scene, subset=r['subset'], rgb_sha256=sha,
                                  z_sha256=hashlib.sha256(depth.numpy().tobytes()).hexdigest(), grid=list(depth.shape),
                                  raw_valid=int(s.valid.sum()), valid=int(depth.isfinite().sum()))), file=f, flush=True)
            save(CACHE/'rgb'/str(i), rgb)
            save(CACHE/'label'/str(i), (depth, k))
    if (HERE/'audit.jsonl').is_file() and (TEMP/'audit.jsonl').read_bytes() != (HERE/'audit.jsonl').read_bytes():
        raise ValueError('Raw or projected label digest changed; review the replay audit before using this cache')


def prediction(out):
    z = ma.recover_depth(out['points'], out['mask'], out['metric_scale'].log())
    depth = z['depth'][0].cpu()
    valid = z['valid'][0].cpu() & depth.isfinite() & (depth > 0)
    return depth, valid


def decode(model, enc):
    out = ma.decode(model, enc)
    out['metric_scale'] = out.pop('log_scale').exp()
    return out


@torch.no_grad()
def features(name, items, deadline):
    global_pass = name in ('B', 'L')
    if global_pass:
        model = load('vit'+name.lower(), DEVICE)
    elif name == 'L_high':
        model = load('vitl', DEVICE)
    else:
        model = Architecture(load('vitb', 'cpu'), 'attention', source=name.removesuffix('_high')).to(DEVICE).eval()
    t = time.monotonic()
    for i, r in enumerate(items):
        rgb = read(CACHE/'rgb'/str(i), DEVICE)[None].float()/255.
        if name == 'L_high':
            enc = ma.encode(model, rgb, HIGH)
            enc['image_hw'] = tuple(read(CACHE/'label'/str(i))[0].shape)
            save(CACHE/f'L{HIGH}'/str(i), {k: v.cpu() if torch.is_tensor(v) else v for k, v in enc.items()})
        elif global_pass:
            for n in (LOW, HIGH, MATCH):
                train = r['subset'] == 'train'
                if n == MATCH and name == 'L' or train and (name == 'L' or n == MATCH):
                    continue
                key = f'{name}{n}'
                enc = ma.encode(model, rgb, n)
                # Identical output/label grid for every arm; encoder still sees the larger RGB.
                enc['image_hw'] = tuple(read(CACHE/'label'/str(i))[0].shape)
                if name == 'B' and n != MATCH:
                    save(CACHE/key/str(i), {k: v.cpu() if torch.is_tensor(v) else v for k, v in enc.items()})
                if not train:
                    save(PRED/key/str(i), prediction(decode(model, enc)))
        else:
            h, w = ma.token_grid(HIGH if name.endswith('_high') else LOW, *rgb.shape[-2:])
            dense = model.dense_features(rgb, None, h, w)
            if not dense.isfinite().all():
                raise ValueError(f'Nonfinite {name} {i}')
            save(CACHE/name/str(i), dense.cpu())
        if i % 40 == 0:
            event('progress', source=name, i=i, seconds=time.monotonic()-t)
        if time.monotonic() > deadline:
            raise TimeoutError(name)
    event('cached', source=name, seconds=time.monotonic()-t, count=len(items), **params(model))


def main(argc: int, *argv: str) -> int:
    init(argv)
    start = time.monotonic()
    if argv[1] == 'smoke':
        for source in ('da3', 'pro'):
            smoke(source)
            release()
    else:
        items = rows()
        for stage in argv[1:]:
            if stage == 'prepare':
                prepare(items)
            else:
                features(stage, items, start+1200)
                release()
    event('complete', elapsed=time.monotonic()-start)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
