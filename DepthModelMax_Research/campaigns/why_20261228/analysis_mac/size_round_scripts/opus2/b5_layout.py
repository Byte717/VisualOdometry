"""Do the frozen encoder features hold more scene layout than our small convolutional decoder reads from them?

A two-block attention head sees the frozen tokens (blocks 6 and 12, pooled to 15 x 20) and adds a correction to the model's own
log depth on that grid; it starts at zero.  Fitted on the cached training photos only, 10 % of rooms set aside to choose the epoch;
development is read once per epoch count chosen that way.  The encoder is not trained.

    python b5_layout.py --model t0 --cache        features and coarse targets
    python b5_layout.py --model t0 --fit          the head, three seeds, and a linear head as reference"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'opus'))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from b1_fields import RUNS, grid  # noqa: E402

ROWS, COLS = 15, 20


def coarse(x, ok):
    """Mean over 8 x 8 cells of the 120 x 160 grid, and the labelled share of each cell."""
    n = x.shape[0]
    a = np.where(ok, x, 0).reshape(n, ROWS, 8, COLS, 8).sum((2, 4))
    c = ok.reshape(n, ROWS, 8, COLS, 8).sum((2, 4))
    return a / np.maximum(c, 1), c / 64


def cache(m):
    clock, net = C.Clock(), C.E.model(RUNS[m])
    keep = {k: [] for k in ('source', 'group', 'z', 'gt', 'tokens')}
    for name in ('arkit_dev', 'hypersim_dev', 'arkit', 'hypersim'):
        photos, chunk, n = C.dev(name) if name.endswith('_dev') else C.train(name), [], 0

        def run(chunk):
            x = C.tensor([p[2] for p in chunk])
            got = {}
            hook = net.project.register_forward_hook(lambda mod, i, o: got.update(maps=i[0].detach()))
            with torch.no_grad():
                field = net(x)[0].float()
                t = F.avg_pool2d(got['maps'][:, 768:].float(), 2).half().cpu().numpy()
            hook.remove()
            z = grid(field.cpu().numpy())
            for j, (pid, group, image, depth, K) in enumerate(chunk):
                ok = (depth >= .1) & (depth <= 20)
                if ok.sum() < 100:
                    continue
                for k, v in zip(keep, (name, group, z[j].astype(np.float16), grid(np.where(ok, np.log(np.maximum(depth, 1e-6)), np.nan)).astype(np.float16), t[j])):
                    keep[k].append(v)
        for p in photos:
            chunk.append(p)
            if len(chunk) == 16:
                run(chunk)
                chunk, n = [], n + 16
                if n % 800 == 0:
                    clock(name, n)
        if chunk:
            run(chunk)
        clock(name, 'done')
    np.savez(HERE / ('layout_%s.npz' % m), **{k: np.array(v) for k, v in keep.items()})


class Head(nn.Module):
    def __init__(self, attention=True, width=256):
        super().__init__()
        self.inside = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width))
        self.depth = nn.Linear(1, width)
        self.place = nn.Parameter(torch.zeros(1, ROWS * COLS, width))
        layer = lambda: nn.TransformerEncoderLayer(width, 8, 4 * width, dropout=.1, activation='gelu', batch_first=True, norm_first=True)
        self.blocks = nn.Sequential(layer(), layer()) if attention else nn.Identity()
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, tokens, q):
        return self.out(self.blocks(self.inside(tokens) + self.depth(q[..., None]) + self.place))[..., 0]


def centred(e, w):
    return e - (e * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1e-6)


def fit(m, attention, seed, d, epochs=24):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    src, grp = d['source'], d['group']
    train = np.isin(src, ('arkit', 'hypersim'))
    rooms = np.unique(grp[train])
    aside = np.isin(grp, rng.permutation(rooms)[:len(rooms) // 10]) & train
    sets = {'fit': np.flatnonzero(train & ~aside), 'aside': np.flatnonzero(aside), 'arkit_dev': np.flatnonzero(src == 'arkit_dev'), 'hypersim_dev': np.flatnonzero(src == 'hypersim_dev')}
    dev = 'mps'
    head = Head(attention).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=.05)
    tok, q, g, w = d['T'], d['Q'], d['G'], d['W']
    steps, step = epochs * (len(sets['fit']) // 64), 0

    def delta(idx):
        head.eval()
        with torch.no_grad():
            return torch.cat([head(tok[i].to(dev).float(), q[i].to(dev)).cpu() for i in torch.from_numpy(idx).split(128)])

    def shape(idx):
        """The scorer's shape error on the 120 x 160 grid after adding the correction, bilinearly enlarged."""
        up = F.interpolate(delta(idx).reshape(-1, 1, ROWS, COLS), size=(120, 160), mode='bilinear', align_corners=False)[:, 0].numpy()
        e = (d['z'][idx].astype(np.float32) + up - d['gt'][idx].astype(np.float32)).reshape(len(idx), -1)
        e = e - np.nanmedian(e, 1, keepdims=True)
        return np.nanmean(np.abs(np.exp(e) - 1), 1).mean()
    before = {k: shape(v) for k, v in sets.items() if k != 'fit'}
    history = []
    for epoch in range(epochs):
        head.train()
        for i in torch.from_numpy(rng.permutation(sets['fit'])).split(64):
            if len(i) < 64:
                continue
            for group in opt.param_groups:
                group['lr'] = 3e-4 * min(1, (step + 1) / 100) * (.05 + .95 * .5 * (1 + np.cos(np.pi * step / steps)))
            y, ww = g[i].to(dev), w[i].to(dev)
            p = q[i].to(dev) + head(tok[i].to(dev).float(), q[i].to(dev))
            e = centred(p - y, ww)
            loss = (((e.square() + 1e-4).sqrt()) * ww).sum() / ww.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step()
            step += 1
        if epoch % 4 == 3:
            history.append((shape(sets['aside']), epoch + 1, shape(sets['arkit_dev']), shape(sets['hypersim_dev']), float(loss)))
    best = min(history)
    print('%s %s seed %d | before: aside %.4f dev %.4f %.4f | after (epoch %d chosen on rooms set aside): aside %.4f dev %.4f %.4f | last epoch dev %.4f %.4f' % (
        m, 'attention' if attention else 'per-cell', seed, before['aside'], before['arkit_dev'], before['hypersim_dev'], best[1], best[0], best[2], best[3], history[-1][2], history[-1][3]), flush=True)


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='t0')
    ap.add_argument('--cache', action='store_true')
    ap.add_argument('--fit', action='store_true')
    a = ap.parse_args(argv[1:])
    if a.cache:
        cache(a.model)
    if a.fit:
        d = dict(np.load(HERE / ('layout_%s.npz' % a.model)))
        gt = d['gt'].astype(np.float32)
        ok = np.isfinite(gt)
        g, w = coarse(gt, ok)
        z, _ = coarse(d['z'].astype(np.float32), ok)
        z_all, _ = coarse(d['z'].astype(np.float32), np.ones_like(ok))
        W = torch.from_numpy(w.reshape(len(w), -1)).float()
        G = torch.from_numpy(g.reshape(len(g), -1)).float()
        Q = torch.from_numpy(np.where(w > 0, z, z_all).reshape(len(z), -1)).float()
        Q = Q - Q.mean(1, keepdim=True)
        d.update(W=W, G=G, Q=Q, T=torch.from_numpy(d['tokens']).flatten(2).transpose(1, 2))
        del d['tokens']
        print('photos', {s: int((d['source'] == s).sum()) for s in np.unique(d['source'])}, flush=True)
        for attention in (False, True):
            for seed in (0, 1) if attention else (0,):
                fit(a.model, attention, seed, d)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
