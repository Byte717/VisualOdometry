"""Bounded one-pass comparison. Same backbone cache, labels, optimizer, order and endpoints."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import random
import time

import torch

from .cache import (CACHE, DEVICE, HIGH, LOW, PRED, SEED, decode, event, init,
                    load, params, prediction, read, release, rows, save)
from ..model import Architecture
from research_reset.training.run_experiment import UPSTREAM
from research_reset.training.trainer import compute_loss

ARMS = {
    'ft': {}, 'high_ft': {},
    'capacity': dict(mode='attention', source='interpolate'),
    'B_tiles': dict(mode='attention', source='vitb'),
    'L_concat': dict(mode='concat', source='vitl', detail=False),
    'L_gate': dict(mode='gate', source='vitl'),
    'L_attention': dict(mode='attention', source='vitl'),
    'DA_concat': dict(mode='concat', source='da3', detail=False),
    'DA_attention': dict(mode='attention', source='da3'),
    'Pro_attention': dict(mode='attention', source='pro'),
    'bins': dict(mode='ordered', routing=False),
    'transport': dict(mode='ordered'),
}
PRIMARY = tuple(ARMS)
ARMS['capacity_concat'] = dict(mode='concat', source='interpolate', detail=False)
REPEAT = ('ft', 'high_ft', 'capacity', 'B_tiles', 'L_attention', 'DA_concat', 'DA_attention',
          'bins', 'transport', 'capacity_concat')
TRANSFER = ('XL_ft', 'XL_DA_concat', 'XL_capacity_concat', 'XL_bins', 'XL_transport')
for _name in TRANSFER:
    ARMS[_name] = ARMS[_name[3:]]


def grid(arm):
    if arm in TRANSFER:
        return 'L', HIGH
    return 'B', HIGH if arm == 'high_ft' else LOW


def order(items, seed):
    """Round robin by scene; alternate indoor and outdoor at every round."""
    groups = defaultdict(lambda: defaultdict(list))
    panel, dev, seen = [], [], set()
    for i, row in enumerate(items):
        scene = (row['dataset'], row['scene'])
        if row['subset'] == 'train':
            groups[scene[0]][scene[1]].append(i)
        elif row['subset'] == 'dev':
            dev.append(i)
            if scene not in seen:
                panel.append(i)
                seen.add(scene)
        else:
            raise ValueError('Unexpected partition')
    rng = random.Random(seed)
    for family, scenes in groups.items():
        for sc, ids in scenes.items():
            if (family, sc) in seen:
                raise ValueError('Scene leakage')
            rng.shuffle(ids)
    train = []
    for j in range(4):
        queues = [[v[j] for v in g.values() if len(v) > j] for g in groups.values()]
        for q in queues:
            rng.shuffle(q)
        while any(queues):
            train.extend(q.pop() for q in queues if q)
    assert len(train)+len(dev) == len(items) and len(train) <= 160
    return train, panel, dev


def make(arm, seed):
    base = load('vit'+grid(arm)[0].lower(), 'cpu')
    base.requires_grad_(True)
    base.encoder.requires_grad_(False)
    opts = ARMS[arm]
    torch.manual_seed(seed)
    model = Architecture(base, **opts, tune_heads=True) if opts else base
    # Keep an offline reference for the endpoint live vs cached check.
    tower = getattr(model, 'dense_encoder', None)
    if tower is not None:
        model.dense_encoder = None
    for head in (model.normal_head, model.mask_head):
        head.requires_grad_(False)  # no direct supervision in this screen
    return model.to(DEVICE), tower


def forward(model, arm, i):
    primary, n = grid(arm)
    enc = read(CACHE/f'{primary}{n}'/str(i), DEVICE)
    if not ARMS[arm]:
        return decode(model, enc)
    source = model.source
    if source == 'interpolate':
        dense = model.dense_features(None, enc['features'], enc['base_h'], enc['base_w'])
    elif source is not None:
        dense = read(CACHE/(source+'_high' if arm in TRANSFER else source)/str(i), DEVICE)
    else:
        dense = None
    return model.forward_features(dict(enc, source=source, dense=dense))


@torch.no_grad()
def evaluate(model, arm, seed, mark, indices):
    model.eval()
    key = f'{arm}_{seed}_{mark}'
    for i in indices:
        out = forward(model, arm, i)
        save(PRED/key/str(i), prediction(out))
    model.train()
    event('eval', key=key, n=len(indices))


def objective(output, name, depth, k):
    typ = 'B' if name == 'ARKitScenes' else 'C'
    recipe = UPSTREAM['loss'][typ]
    keys = ('global', 'normal') if typ == 'B' else ('global',)
    terms = {'points': {key: recipe['points'][key] for key in keys}, 'metric_scale': recipe['metric_scale']}
    cfg = {typ: terms, 'distribution_weight': .05 if 'bin_logits' in output else 0}
    batch = dict(depth=depth[None], normal=None, intrinsics=k[None], is_metric=[True],
                 depth_mask_fin=depth[None].isfinite(), label_type=[typ])
    return compute_loss({k: v.cpu() for k, v in output.items()}, batch, cfg, 'cpu')


@torch.no_grad()
def check_live(model, tower, arm, i):
    """Validate the paired feature experiment against an actual trained, single-RGB forward."""
    from ..model import ma
    model.eval()
    cached = forward(model, arm, i)
    if tower is not None:
        model.dense_encoder = tower.to(DEVICE).eval()
    rgb = read(CACHE/'rgb'/str(i), DEVICE)[None].float()/255.
    _, n = grid(arm)
    enc = model.encode(rgb, n) if ARMS[arm] else ma.encode(model, rgb, n)
    enc['image_hw'] = cached['mask'].shape[-2:]
    live = model.forward_features(enc) if ARMS[arm] else decode(model, enc)
    for key in ('points', 'metric_scale', 'mask'):
        torch.testing.assert_close(cached[key], live[key], rtol=1e-5, atol=1e-5)
    difference = max((cached[k]-live[k]).abs().max().item() for k in ('points', 'metric_scale', 'mask'))
    native = model.infer(rgb[0], n, use_fp16=False)
    valid = (native['depth'].isfinite() & (native['depth'] > 0)).sum().item()
    if not valid:
        raise ValueError(f'No valid RGB-only inference: {arm}')
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
    return dict(cached_max_abs=difference, native_valid=valid, trainable_sha256=digest.hexdigest())


def run(arm, seed, items, deadline):
    t = time.monotonic()
    train, panel, dev = order(items, seed)
    model, tower = make(arm, seed)
    old, new = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (new if name.startswith('adapter.') else old).append(p)
    opt = torch.optim.AdamW([dict(params=old, lr=2.5e-6), dict(params=new, lr=1e-4)])
    event('arm', name=arm, seed=seed, options=ARMS[arm], **params(model), train=train,
          new=sum(p.numel() for p in new))
    with torch.no_grad():
        ref = '%s%d' % grid(arm)
        d0, m0 = read(PRED/ref/str(panel[0]))
        d1, m1 = prediction(forward(model.eval(), arm, panel[0]))
        torch.testing.assert_close(d0, d1, rtol=0, atol=0)
        assert torch.equal(m0, m1)
    model.train()
    for step, i in enumerate(train, 1):
        if time.monotonic() > deadline:
            raise TimeoutError(arm)
        opt.zero_grad(set_to_none=True)
        out = forward(model, arm, i)
        loss, terms = objective(out, items[i]['dataset'], *read(CACHE/'label'/str(i)))
        if not torch.isfinite(loss):
            raise ValueError((arm, step, i))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(old+new, 1., error_if_nonfinite=True)
        opt.step()
        event('step', arm=arm, seed=seed, step=step, index=i, loss=float(loss.detach()),
              norm=float(norm), seconds=time.monotonic()-t, **terms)
        if step in (40, 80) and step < len(train):
            evaluate(model, arm, seed, str(step), panel)
    evaluate(model, arm, seed, 'end', dev)
    opt.zero_grad(set_to_none=True)
    del opt, out, loss
    audit = check_live(model, tower, arm, panel[0])
    event('completed_arm', name=arm, seed=seed, seconds=time.monotonic()-t, **audit)


def main(argc: int, *argv: str) -> int:
    init(argv)
    t = time.monotonic()
    items = rows()
    seed = int(argv[1]) if argc > 1 else SEED
    selected = {'repeat': REPEAT, 'transfer': TRANSFER}.get(argv[2] if argc == 3 else '', argv[2:] or PRIMARY)
    for arm in selected:
        run(arm, seed, items, t+2400)
        release()
    event('complete', elapsed=time.monotonic()-t)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
