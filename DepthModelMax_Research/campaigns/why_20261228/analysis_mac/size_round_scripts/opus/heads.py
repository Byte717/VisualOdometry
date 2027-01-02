"""Retrain only the scene head (LayerNorm + MLP 768-128-5) of our trained models on cached inputs, with the trunk frozen.

The photo's depth shape is then fixed, so the training loss is exact on the cached quantiles of log(pred / true): with d0, d1 the
changes of the size and focal outputs, the camera-guessed error of each pixel is q + d0 + d1 and the camera-given one q - df + d0.
Arms differ in the zoom of the photos they see (training photos only) or in the size loss:
  now    the present recipe: every photo zoomed 0.8-1.25                  half   half the photos at zoom 1, half as now
  keep   every photo at zoom 1                                            *_rel  metric term charged as |pred / true - 1| (the score)
Judged on development photos as they are (clean).
"""
import copy
import sys

import numpy as np
import torch
from torch import nn

import common as C

S = ('s0', 's1', 's2')


def robust(x):
    return (x.square() + 1e-4).sqrt() - .01


def table(name, m):
    d = np.load(C.HERE / name)
    old = torch.from_numpy(d[m + '_scene']).float()
    df = torch.from_numpy(d[m + '_df']).float()
    return dict(source=d['source'], group=d['group'], x=torch.from_numpy(d[m + '_pooled']).float(), old=old, df=df,
                q=torch.from_numpy(d[m + '_q']).float(), zoom=d['zoom'])


def loss_of(out, t, i, rel):
    d0, d1 = out[:, 0] - t['old'][i, 0], out[:, 1] - t['old'][i, 1]
    u = t['q'][i] + (d0 + d1)[:, None]
    k = t['q'][i] - t['df'][i][:, None] + d0[:, None]
    metric = (u.clamp(-9, 9).exp() - 1).abs().mean() if rel else robust(u).mean()
    f = robust(t['df'][i] + d1).mean() + robust(out[:, 2] - t['old'][i, 1] + t['df'][i]).mean()   # fy: the same target as fx
    return metric + .5 * robust(k).mean() + .4 * f / 2


def draw(t, rng, n, pools):
    """three quarters iPad, one quarter rendered, as in training"""
    r = n // 4
    return np.concatenate([rng.choice(pools['arkit'], n - r), rng.choice(pools['hypersim'], r)])


def score(head, t, m):
    with torch.no_grad():
        out = head(t['x'])
    d0, d1 = (out[:, 0] - t['old'][:, 0]).numpy(), (out[:, 1] - t['old'][:, 1]).numpy()
    q, df, res = t['q'].numpy().astype(np.float64), t['df'].numpy(), {}
    for name in ('arkit_dev', 'hypersim_dev'):
        i = t['source'] == name
        s = np.median(q[i], 1) + (d0 + d1)[i]
        res[name] = dict(raw=C.absrel(q[i], (d0 + d1)[i]).mean(), lean=s.mean(), size=np.abs(s).mean(), sd=np.abs(s - s.mean()).mean(), focal=(df + d1)[i].mean(),
                         rawK=C.absrel(q[i], d0[i] - df[i]).mean(), leanK=(np.median(q[i], 1) - df[i] + d0[i]).mean())
    return {k: (res['arkit_dev'][k], res['hypersim_dev'][k], (res['arkit_dev'][k] + res['hypersim_dev'][k]) / 2) for k in res['arkit_dev']}


def fit(head, parts, rel, seed, steps=1500, batch=64, lr=2e-4, average=True):
    """parts: [(share, table)]"""
    head = copy.deepcopy(head)
    rng = np.random.default_rng(seed)
    decay = [p for p in head.parameters() if p.ndim > 1]
    rest = [p for p in head.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': .05}, {'params': rest, 'weight_decay': 0.}], lr=lr)
    pools = [{s: np.flatnonzero(t['source'] == s) for s in ('arkit', 'hypersim')} for _, t in parts]
    mean, seen = None, 0
    for step in range(steps):
        for g in opt.param_groups:
            g['lr'] = lr * (.1 + .9 * .5 * (1 + np.cos(np.pi * step / steps)))
        loss = 0.
        for (share, t), pool in zip(parts, pools):
            i = draw(t, rng, max(4, int(round(batch * share))), pool)
            loss = loss + share * loss_of(head(t['x'][i]), t, i, rel)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if average and step >= .75 * steps:
            now = {k: v.detach().clone() for k, v in head.state_dict().items()}
            mean = now if mean is None else {k: mean[k] + (now[k] - mean[k]) / (seen + 1) for k in now}
            seen += 1
    if average:
        head.load_state_dict(mean)
    return head


def main(argc, *argv):
    torch.set_num_threads(6)
    show = lambda tag, r: print('%-12s raw %.4f %.4f = %.4f | lean %+.3f %+.3f | |s| %.3f %.3f, own mean removed %.3f %.3f | focal %+.3f %+.3f | camera given raw %.4f lean %+.3f %+.3f' % (
        tag, *r['raw'], *r['lean'][:2], *r['size'][:2], *r['sd'][:2], *r['focal'][:2], r['rawK'][2], *r['leanK'][:2]), flush=True)
    total = {}
    for m in S:
        net = C.E.model(C.OURS[m], 'cpu')
        head = net.scene.train()
        dev, aug, keep = table('clean.npz', m), table('aug.npz', m), table('keep.npz', m)
        with torch.no_grad():
            print(m, 'cached outputs match the head to', float((head(dev['x']) - dev['old']).abs().max()))
        r = score(head, dev, m)
        show(m + ' as is', r)
        total.setdefault('as is', []).append(r)
        for arm, parts, rel in (('now', [(1., aug)], False), ('half', [(.5, keep), (.5, aug)], False), ('keep', [(1., keep)], False),
                                ('now_rel', [(1., aug)], True), ('half_rel', [(.5, keep), (.5, aug)], True), ('keep_rel', [(1., keep)], True)):
            runs = [score(fit(head, parts, rel, seed), dev, m) for seed in range(3)]
            r = {k: tuple(np.mean([x[k] for x in runs], 0)) for k in runs[0]}
            show(m + ' ' + arm, r)
            total.setdefault(arm, []).append(r)
    print('MEAN OF THE THREE MODELS')
    for arm, rs in total.items():
        show(arm, {k: tuple(np.mean([x[k] for x in rs], 0)) for k in rs[0]})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
