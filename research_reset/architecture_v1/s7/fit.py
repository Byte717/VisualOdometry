"""Scale-pathway arms on the frozen 3,600-token MoGe-2 ViT-L: calibration, CLS head, dense metric consensus heads.

  python -m research_reset.architecture_v1.s7.fit aux                 per-frame targets (GT used for fitting/scoring only)
  python -m research_reset.architecture_v1.s7.fit calibrate
  python -m research_reset.architecture_v1.s7.fit cls select | cls final
  python -m research_reset.architecture_v1.s7.fit dmc select KIND | dmc final KIND      KIND in ce, U, W
Selection uses `inner` only (PROTOCOL.md); final runs use the selected setting with seeds 0, 1, 2.
"""
from __future__ import annotations

import copy
import json
import random
import time

import torch

from . import dmc
from .assets import CACHE, HERE
from .cache import DEVICE, frames, load, log, sample, save

FIT_ROLES = ('train', 's6_train')
PRED_ROLES = ('inner', 'dev', 's6_dev', 'sun')
SEEDS = (0, 1, 2)
OUT = HERE/'runs'
PRED = CACHE/'pred'
LAMBDA = 1.0


def rows(roles):
    return [r for r in frames() if r['role'] in roles]


def log_target(gt, z_rel, valid):
    both = valid & torch.isfinite(gt) & (gt > 0) & (z_rel > 0)
    if both.sum() < 20:
        return None
    return (gt[both].log()-z_rel[both].log()).median()


def aux():
    for r in frames():
        path = CACHE/'aux'/f"{r['id']}.pt"
        if path.exists():
            continue
        f = load(CACHE/'t3600'/f"{r['id']}.pt")
        o = load(CACHE/'o3600'/f"{r['id']}.pt")
        gt = sample(r['id'])[1]
        h, w = f['base_h'], f['base_w']
        logr = torch.where(o['valid'], o['z_rel'].clamp_min(1e-8).log(), 0.)
        rho, frac, _ = dmc.cell_mean(logr, o['valid'], h, w)
        target, count = dmc.cell_targets(gt, h, w)
        gtlog, _, gtcount = dmc.cell_mean(torch.where(torch.isfinite(gt), gt.clamp_min(1e-6).log(), 0.),
                                          torch.isfinite(gt) & (gt > 0), h, w)
        t = log_target(gt, o['z_rel'], o['valid'])
        extra = {}
        if (CACHE/'o1728'/f"{r['id']}.pt").exists():
            o2 = load(CACHE/'o1728'/f"{r['id']}.pt")
            t2 = log_target(gt, o2['z_rel'], o2['valid'])
            extra = dict(log_target_1728=None if t2 is None else float(t2), cls_1728=float(o2['log_scale']))
        save(path, dict(rho=rho, cell_valid=frac >= .5, target=target.half(), count=count, gt_cell_log=gtlog,
                        gt_cell_count=gtcount, log_target=None if t is None else float(t), cls=float(o['log_scale']),
                        coverage=dmc.coverage(gt), **extra))
    log('aux', frames=len(frames()))


def info(r):
    return load(CACHE/'aux'/f"{r['id']}.pt")


# ----------------------------------------------------------------------------------------------- calibration
def calibrate():
    fit = [(r, info(r)) for r in rows(FIT_ROLES)]
    fit = [(r, a) for r, a in fit if a['log_target'] is not None]
    med = lambda xs: torch.tensor(xs).median().item()
    cal = med([a['log_target']-a['cls'] for _, a in fit])
    fam = {d: med([a['log_target']-a['cls'] for r, a in fit if r['dataset'] == d]) for d in ('ARKitScenes', 'Argoverse2')}
    s6 = [a for r, a in fit if r['role'] == 's6_train' and a.get('log_target_1728') is not None]
    cal_s6 = med([a['log_target_1728']-a['cls_1728'] for a in s6])
    record = dict(cal=cal, cal_family=fam, cal_s6=cal_s6, n=len(fit), n_s6=len(s6))
    (OUT/'calibration.json').parent.mkdir(parents=True, exist_ok=True)
    (OUT/'calibration.json').write_text(json.dumps(record, indent=1))
    for r in rows(PRED_ROLES):
        a = info(r)
        save(PRED/'cal'/'0'/f"{r['id']}.pt", dict(log_scale=a['cls']+cal))
        save(PRED/'cal_family'/'0'/f"{r['id']}.pt", dict(log_scale=a['cls']+fam.get(r['dataset'], cal)))
        if 'cls_1728' in a:
            save(PRED/'cal_s6'/'0'/f"{r['id']}.pt", dict(log_scale=a['cls_1728']+cal_s6, tokens=1728))
    log('calibrated', **record)


# ----------------------------------------------------------------------------------------------- CLS head
def cls_head():
    from .cache import model
    return copy.deepcopy(model().scale_head).float().cpu()


def cls_data(roles):
    out = []
    for r in rows(roles):
        a = info(r)
        if a['log_target'] is None and r['role'] in FIT_ROLES:
            continue
        out.append((r, load(CACHE/'t3600'/f"{r['id']}.pt")['cls'], a['log_target']))
    return out


def train_cls(lr, seed, epochs, data, inner, base):
    torch.manual_seed(seed)
    head = copy.deepcopy(base).requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.)
    x = torch.stack([c for _, c, _ in data])
    y = torch.tensor([t for _, _, t in data])
    xi = torch.stack([c for _, c, t in inner if t is not None])
    yi = torch.tensor([t for _, _, t in inner if t is not None])
    curve, g = [], torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs+1):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 8):
            b = perm[i:i+8]
            loss = ((head(x[b]).squeeze(1)-y[b])**2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step()
        with torch.no_grad():
            curve.append((epoch, (head(xi).squeeze(1)-yi).abs().mean().item()))
    return head, curve


def cls(stage):
    base = cls_head()
    data, inner = cls_data(FIT_ROLES), cls_data(('inner',))
    with torch.no_grad():
        start = (base(torch.stack([c for _, c, t in inner if t is not None])).squeeze(1)
                 - torch.tensor([t for _, _, t in inner if t is not None])).abs().mean().item()
    sel = OUT/'cls_select.json'
    if stage == 'select':
        res = {}
        for lr in (1e-5, 1e-4, 1e-3):
            _, curve = train_cls(lr, 0, 40, data, inner, base)
            res[str(lr)] = curve
        best = min(((lr, e, v) for lr, c in res.items() for e, v in c), key=lambda x: x[2])
        sel.write_text(json.dumps(dict(curves=res, untouched_inner=start, lr=float(best[0]), epochs=best[1],
                                       inner_abs_log=best[2]), indent=1))
        log('cls_select', lr=best[0], epochs=best[1], inner=best[2], untouched=start)
        return
    s = json.loads(sel.read_text())
    for seed in SEEDS:
        head, curve = train_cls(s['lr'], seed, s['epochs'], data, inner, base)
        with torch.no_grad():
            for r, c, _ in cls_data(PRED_ROLES):
                save(PRED/'CLS'/str(seed)/f"{r['id']}.pt", dict(log_scale=head(c[None]).item()))
        (OUT/f'CLS_{seed}.json').write_text(json.dumps(dict(curve=curve, **s), indent=1))
        log('cls_final', seed=seed, inner=curve[-1][1])


# ----------------------------------------------------------------------------------------------- DMC heads
def batch(r, device=DEVICE):
    f = load(CACHE/'t3600'/f"{r['id']}.pt", device)
    a = load(CACHE/'aux'/f"{r['id']}.pt", device)
    return f['features'][None].float(), f['cls'][None], a


def forward(head, r):
    x, c, a = batch(r)
    logits = head(x, c)
    mu, var = dmc.moments(logits)
    valid = a['cell_valid'][None]
    gu, _ = dmc.consensus(mu, var, a['rho'][None], valid, 'uniform')
    gw, extra = dmc.consensus(mu, var, a['rho'][None], valid, 'weighted')
    return logits, mu, var, gu, gw, extra, a


def train_dmc(kind, lr, seed, epochs, eval_every=2):
    torch.manual_seed(seed)
    random.seed(seed)
    head = dmc.Head().to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    data = [r for r in rows(FIT_ROLES) if info(r)['log_target'] is not None]
    inner = rows(('inner',))
    order = random.Random(seed)
    curve, t0, accum = [], time.time(), 8
    for epoch in range(1, epochs+1):
        head.train()
        items = data[:]
        order.shuffle(items)
        totals = dict(ce=0., scale=0.)
        for j, r in enumerate(items):
            logits, mu, var, gu, gw, _, a = forward(head, r)
            ce = dmc.cross_entropy(logits, a['target'][None].float(), a['count'][None])
            loss = ce
            if kind != 'ce':
                g = gu if kind == 'U' else gw
                scale = (g-a['log_target']).abs().mean()
                loss = loss+LAMBDA*scale
                totals['scale'] += float(scale)
            (loss/accum).backward()
            totals['ce'] += float(ce)
            if (j+1) % accum == 0 or j+1 == len(items):
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
                opt.step()
                opt.zero_grad(set_to_none=True)
        row = dict(epoch=epoch, train_ce=totals['ce']/len(items), train_scale=totals['scale']/len(items), seconds=time.time()-t0)
        if epoch % eval_every == 0 or epoch == epochs:
            row.update(evaluate_inner(head, inner))
        curve.append(row)
        log('dmc_epoch', head=kind, lr=lr, seed=seed, **row)
    return head, curve


@torch.no_grad()
def evaluate_inner(head, inner):
    head.eval()
    ce, eu, ew = [], [], []
    for r in inner:
        logits, mu, var, gu, gw, _, a = forward(head, r)
        ce.append(float(dmc.cross_entropy(logits, a['target'][None].float(), a['count'][None])))
        if a['log_target'] is not None:
            eu.append(abs(float(gu)-a['log_target']))
            ew.append(abs(float(gw)-a['log_target']))
    head.train()
    mean = lambda x: sum(x)/len(x)
    return dict(inner_ce=mean(ce), inner_abs_log_U=mean(eu), inner_abs_log_W=mean(ew))


CRITERION = dict(ce='inner_ce', U='inner_abs_log_U', W='inner_abs_log_W')


@torch.no_grad()
def predict(head, kind, seed):
    head.eval()
    for r in rows(PRED_ROLES):
        logits, mu, var, gu, gw, extra, a = forward(head, r)
        save(PRED/f'DMC_{kind}'/str(seed)/f"{r['id']}.pt",
             dict(log_scale_U=float(gu), log_scale_W=float(gw), mu=mu[0].cpu(), var=var[0].cpu(),
                  n_eff=float(extra['n_eff']), nominal_se=float(extra['nominal_se']),
                  n_cells=int(a['cell_valid'].sum())))


def dmc_stage(stage, kind):
    sel = OUT/f'DMC_{kind}_select.json'
    if stage == 'select':
        res = {}
        for lr in (3e-4, 1e-3):
            head, curve = train_dmc(kind, lr, 0, 30)
            res[str(lr)] = curve
        best = min(((lr, row['epoch'], row[CRITERION[kind]]) for lr, c in res.items() for row in c
                    if CRITERION[kind] in row), key=lambda x: x[2])
        sel.write_text(json.dumps(dict(curves=res, lr=float(best[0]), epochs=best[1], criterion=CRITERION[kind],
                                       inner=best[2]), indent=1))
        log('dmc_select', head=kind, lr=best[0], epochs=best[1], inner=best[2])
        return
    s = json.loads(sel.read_text())
    for seed in SEEDS:
        if (OUT/f'DMC_{kind}_{seed}.json').exists():
            continue
        head, curve = train_dmc(kind, s['lr'], seed, s['epochs'])
        predict(head, kind, seed)
        save(CACHE/'heads'/f'DMC_{kind}_{seed}.pt', head.state_dict())
        (OUT/f'DMC_{kind}_{seed}.json').write_text(json.dumps(dict(curve=curve, lr=s['lr'], epochs=s['epochs']), indent=1))


def main(argc: int, *argv: str) -> int:
    OUT.mkdir(exist_ok=True)
    if argv[1] == 'aux':
        aux()
    elif argv[1] == 'calibrate':
        calibrate()
    elif argv[1] == 'cls':
        cls(argv[2])
    elif argv[1] == 'dmc':
        dmc_stage(argv[2], argv[3])
    else:
        raise ValueError(argv[1])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
