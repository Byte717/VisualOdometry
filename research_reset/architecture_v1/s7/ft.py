"""Decoder fine-tuning controls on cached (frozen) MoGe-2 ViT-L encoder features at 1,728 tokens.

  python -m research_reset.architecture_v1.s7.ft ARM SEED      ARM in FT_s6, FT_lo, FT_hi

FT_s6  S6 recipe: s6_train only, 160 steps, batch 1, constant LR 2.5e-6, global(+edge) + metric-scale terms,
       neck + points + scale heads trainable (normal and mask heads frozen), as research_reset/architecture_v1/s6/learn.py.
FT_lo / FT_hi  train ∪ s6_train, one pass, batch 4 (200 updates), warm-up 20 then cosine, LR 2.5e-6 / 2.5e-5,
       full upstream objective per label type (normal_map omitted: no GT normals), neck + points + mask + scale heads.
Evaluation decodes cached features of dev, s6_dev and sun at 3,600 (primary) and 1,728 tokens.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time

import torch

from .assets import CACHE, HERE
from .cache import DEVICE, frames, load, log, model, sample, save
from research_reset.models import moge_adapter as ma
from research_reset.training.run_experiment import UPSTREAM
from research_reset.training.trainer import compute_loss

ARMS = {
    'FT_s6': dict(roles=('s6_train',), lr=2.5e-6, accum=1, schedule='constant', full=False, mask=False),
    'FT_lo': dict(roles=('train', 's6_train'), lr=2.5e-6, accum=4, schedule='cosine', full=True, mask=True),
    'FT_hi': dict(roles=('train', 's6_train'), lr=2.5e-5, accum=4, schedule='cosine', full=True, mask=True),
}
EVAL = ('dev', 's6_dev', 'sun')
LABEL = {'ARKitScenes': 'B', 'Argoverse2': 'C'}


def loss_config(full):
    cfg = {}
    for typ in ('B', 'C'):
        recipe = copy.deepcopy(UPSTREAM['loss'][typ])
        recipe.pop('normal', None)          # normal_map needs GT normals, unavailable for these labels
        if not full:
            keys = ('global', 'normal') if typ == 'B' else ('global',)
            recipe = {'points': {k: recipe['points'][k] for k in keys}, 'metric_scale': recipe['metric_scale']}
        cfg[typ] = recipe
    return cfg


def objective(out, r, cfg):
    _, depth, k = sample(r['id'])
    typ = LABEL[r['dataset']]
    fin = torch.isfinite(depth)
    batch = dict(depth=depth[None], normal=None, intrinsics=k[None], is_metric=[True], depth_mask_fin=fin[None],
                 depth_mask_inf=torch.zeros_like(fin)[None], label_type=[typ])
    return compute_loss({k_: v.cpu() if torch.is_tensor(v) else v for k_, v in out.items()}, batch, cfg, 'cpu')


def decode(m, r, n):
    c = load(CACHE/f't{n}'/f"{r['id']}.pt", DEVICE)
    depth = sample(r['id'])[1]
    enc = dict(features=c['features'].float()[None], cls=c['cls'][None], base_h=c['base_h'], base_w=c['base_w'],
               image_hw=tuple(depth.shape))
    out = ma.decode(m, enc)
    out['metric_scale'] = out.pop('log_scale').exp()
    return out


def run(arm, seed):
    spec = ARMS[arm]
    torch.manual_seed(seed)
    m = model()
    trainable = [m.neck, m.points_head, m.scale_head] + ([m.mask_head] if spec['mask'] else [])
    for mod in trainable:
        mod.requires_grad_(True)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec['lr'])
    data = [r for r in frames() if r['role'] in spec['roles']]
    random.Random(seed).shuffle(data)
    if arm == 'FT_s6':
        data = data[:160]
    updates = math.ceil(len(data)/spec['accum'])
    warm = 20

    def factor(step):
        if spec['schedule'] == 'constant':
            return 1.
        return min(1., (step+1)/warm)*.5*(1+math.cos(math.pi*min(1., step/updates)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    cfg = loss_config(spec['full'])
    out_dir = HERE/'runs'
    out_dir.mkdir(exist_ok=True)
    t0, step = time.time(), 0
    m.train()
    log('ft_start', arm=arm, seed=seed, frames=len(data), updates=updates, trainable=sum(p.numel() for p in params))
    with (out_dir/f'{arm}_{seed}.jsonl').open('w') as f:
        for j, r in enumerate(data):
            out = decode(m, r, 1728)
            loss, terms = objective(out, r, cfg)
            if not torch.isfinite(loss):
                raise ValueError((arm, seed, j))
            (loss/spec['accum']).backward()
            if (j+1) % spec['accum'] == 0 or j+1 == len(data):
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                print(json.dumps(dict(step=step, loss=float(loss), norm=float(norm), lr=sched.get_last_lr()[0],
                                      seconds=time.time()-t0, **terms)), file=f, flush=True)
    m.eval()
    digest = hashlib.sha256()
    for name, p in m.named_parameters():
        if p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
    with torch.no_grad():
        roles, tokens = (('s6_dev',), (1728,)) if arm == 'FT_s6' else (EVAL, (3600, 1728))   # FT_s6: S6 reproduction only
        for r in [r for r in frames() if r['role'] in roles]:
            for n in tokens:
                out = decode(m, r, n)
                rec = ma.recover_depth(out['points'], out['mask'], out['metric_scale'].log())
                valid = rec['valid'][0] & torch.isfinite(rec['depth'][0]) & (rec['depth'][0] > 0)
                # fp16 with NaN outside the model's valid mask (relative rounding <= 4.9e-4)
                save(CACHE/'pred'/f'{arm}@{n}'/str(seed)/f"{r['id']}.pt",
                     dict(depth=torch.where(valid, rec['depth'][0], torch.nan).half().cpu()))
    log('ft_done', arm=arm, seed=seed, seconds=time.time()-t0, updates=step, trainable_sha256=digest.hexdigest())


def main(argc: int, *argv: str) -> int:
    run(argv[1], int(argv[2]))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
