"""Oracle-only geometry screen: python -m research_reset.match.geometry_probe --run NAME.

Asks the cheapest question first: with the true depth in its keys and values, does a predictor of hidden DINOv2 features
do better than the same predictor without depth, and does its error rise when the depth is made wrong?  Drafted by an
outside job (GPT-6.3-astra) and reviewed here.
"""
import argparse
import copy
import sys

import cv2
import numpy as np
import torch
from torch import nn

from research_reset.match import bench
from research_reset.match import data, train

H, W = 18, 24
LEVELS, SCALES = (.05, .1, .2, .4), (.5, .8, 1.25, 2.)
LABELS = ['oracle', *(f'smooth_{x}' for x in LEVELS), 'shuffled', *(f'x{x}' for x in SCALES)]
Y, X = np.indices((H, W)).reshape(2, -1)
UV = np.stack(((X + .5) * data.W / W - .5, (Y + .5) * data.H / H - .5), 1).astype('f')


def masks():
    rng = np.random.default_rng(17)
    for _ in range(2):
        visible = rng.permutation(12)[Y // 6 * 4 + X // 6] < 5
        yield np.flatnonzero(visible), np.flatnonzero(~visible)


@torch.no_grad()
def context(enc, rgb, visible):
    keep = np.isin(np.arange(H * W), visible).reshape(H, W)
    pixels = torch.as_tensor(keep.repeat(14, 0).repeat(14, 1), device=rgb.device)
    x = enc.prepare_tokens_with_masks(((rgb - enc.mean) / enc.std) * pixels)
    x = x.index_select(1, torch.as_tensor(np.r_[0, visible + 1], device=rgb.device))
    for block in enc.blocks:
        x = block(x)
    return enc.norm(x)[:, 1:]


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        xy = torch.from_numpy((UV + .5) / np.array([data.W, data.H], 'f') * 2 - 1)
        self.register_buffer('xy', xy)
        self.position = nn.Sequential(nn.Linear(2, 96), nn.GELU(), nn.Linear(96, 96))
        self.norm = nn.LayerNorm(384)
        self.kv = nn.Linear(384 + 6, 192)
        self.out = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 192), nn.GELU(), nn.Linear(192, 384))

    def forward(self, hidden, visible, tokens, rays, points):
        q = self.position(self.xy[hidden])
        k, v = self.kv(torch.cat((self.norm(tokens), rays, points), -1)).chunk(2, -1)
        weights = (q @ (k + self.position(self.xy[visible])).transpose(1, 2) / 96**.5).softmax(-1)
        return self.out(q + weights @ v)


def prepare(rows):
    images, depths, rays = [], [], []
    for row in rows:
        rgb, z, K = data.load(row)
        images.append(cv2.resize(rgb, (14 * W, 14 * H)))
        depths.append(z[UV[:, 1].round().astype(int), UV[:, 0].round().astype(int)])
        rays.append(np.c_[UV, np.ones(len(UV), 'f')] @ np.linalg.inv(K).T)
    return np.stack(images), np.stack(depths), np.stack(rays)


def geometry(z, donor, visible, rng):
    valid = lambda d: (d >= data.MIN_DEPTH) & (d <= data.MAX_DEPTH)
    # Fixed count, no validity channel; choose once, independently of the query set.
    support = visible[valid(z[visible])]
    if donor is not None:
        support = support[valid(donor[support])]
    if len(support) < 64:
        return None
    ids = rng.choice(support, 64, replace=False)
    base = z[ids]
    if donor is None:
        return ids, base[None]
    field = cv2.resize(rng.standard_normal((4, 5)), (W, H)).ravel()[ids]
    field = (field - field.mean()) / field.std()
    a, b = np.log(base), np.log(donor[ids])
    wrong = np.exp(a.mean() + (b - b.mean()) * a.std() / max(b.std(), 1e-6))
    return ids, np.stack([base, *(base * np.exp(s * field) for s in LEVELS),
                          wrong, *(base * s for s in SCALES)]).astype('f')


@torch.no_grad()
def cache(enc, rows, device, rng, dev=False):
    images, depths, rays = prepare(rows)
    donors = np.roll(np.arange(len(rows)), len(rows) // 2)
    batches, kept = [], []
    for start in range(0, len(rows), 8):
        rgb = torch.from_numpy(images[start:start+8]).permute(0, 3, 1, 2).contiguous().to(device)
        full = enc(rgb, (H, W), taps=(8,))[0].flatten(2).transpose(1, 2)
        for visible, hidden in masks():
            ctx = context(enc, rgb, visible)
            samples = []
            for j in range(len(rgb)):
                i = start + j
                if dev and rows[i]['group'] == rows[donors[i]]['group']:
                    raise ValueError('Need cross-scene donors')
                sample = geometry(depths[i], depths[donors[i]] if dev else None, visible, rng)
                if sample is not None:
                    ids, values = sample
                    samples.append((j, ids, rays[i, ids], values))
                    kept.append(i)
            if samples:
                idx, ids, ray, values = [torch.as_tensor(np.stack(a), device=device) for a in zip(*samples)]
                q = torch.as_tensor(hidden, device=device).expand(len(idx), -1)
                loc = torch.as_tensor(np.searchsorted(visible, np.stack([s[1] for s in samples])), device=device)
                tokens = ctx.index_select(0, idx).gather(1, loc.unsqueeze(-1).expand(-1, -1, 384))
                target = full.index_select(0, idx).index_select(1, q[0])
                batches.append((q, ids, tokens, ray, values.unsqueeze(-1), target))
    if not batches:
        raise ValueError('No masks with 64 valid visible depth samples')
    return [torch.cat(a) for a in zip(*batches)], np.array(kept), donors


def errors(models, q, ids, tokens, ray, z, target):
    def score(model, points):
        return (model(q, ids, tokens, ray, points) - target).abs().mean((1, 2))
    blank = score(models[1], torch.zeros_like(ray))
    return torch.stack([score(models[0], ray * d) for d in z.unbind(1)] + [blank], 1)


def rho(x, y):
    def rank(v):
        diff = np.subtract.outer(v, v)
        return (diff > 0).sum(1) + .5 * (diff == 0).sum(1)
    return float(np.corrcoef(rank(x), rank(y))[0, 1]) if np.ptp(y) else None


@torch.no_grad()
def position_mean(tensors):
    """The mean training target at each position: a predictor that learns nothing about the photo."""
    q, target = tensors[0], tensors[-1]
    total, count = target.new_zeros((H * W, 384)), target.new_zeros(H * W)
    total.index_add_(0, q.flatten(), target.flatten(0, 1))
    count.index_add_(0, q.flatten(), torch.ones_like(q.flatten(), dtype=target.dtype))
    return total / count.clamp_min(1)[:, None]


@torch.no_grad()
def evaluate(models, cached, rows, prior):
    tensors, kept, donors = cached
    scores = torch.cat([errors(models, *b) for b in zip(*(t.split(16) for t in tensors))])
    floor = torch.cat([(prior[q] - y).abs().mean((1, 2)) for q, y in zip(tensors[0].split(16), tensors[-1].split(16))])
    scores = torch.cat((scores, floor[:, None]), 1).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite latent error')
    frames = []
    for i in np.unique(kept):
        s = scores[kept == i].mean(0)
        frames.append(dict(id=rows[i]['id'], group=rows[i]['group'], donor=rows[donors[i]]['id'],
                           masks=int((kept == i).sum()), mae=dict(zip(LABELS + ['blank', 'position_mean'], s.tolist())),
                           shape_rho=rho((0, *LEVELS), s[:1 + len(LEVELS)]),
                           scale_rho=rho(np.abs(np.log((1, *SCALES))).round(8),
                                         np.r_[s[0], s[-len(SCALES)-1:-1]])))
    means = {k: float(np.mean([f['mae'][k] for f in frames])) for k in frames[0]['mae']}
    summary = dict(mae=means, gap_vs_oracle={k: v - means['oracle'] for k, v in means.items()})
    for key in ('shape_rho', 'scale_rho'):
        values = [f[key] for f in frames if f[key] is not None]
        summary[key] = float(np.mean(values)) if values else None
        groups = {}
        for f in frames:
            if f[key] is not None:
                groups.setdefault(f['group'], []).append(f[key])
        summary[key + '_by_scene'] = float(np.mean([np.mean(g) for g in groups.values()])) if groups else None
    return dict(summary=summary, frames=frames, skipped=len(rows) - len(frames))


def main(argc: int, *argv: str) -> int:
    from research_reset.match import candidates
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', default='geometry_probe')
    name = parser.parse_args(argv[1:argc]).run
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    device = bench.pick_device().type
    enc = candidates._Prefix()
    state = torch.load(train.DINO, map_location='cpu', weights_only=True)
    omitted = tuple(f'blocks.{i}.' for i in range(8, 12))
    enc.load_state_dict({k: v for k, v in state.items() if not k.startswith(omitted)})
    enc.requires_grad_(False).eval().to(device)
    sources = ('hypersim', 'arkit')
    rows = [r for src in sources for r in rng.permutation(data.rows(src, 'train'))[:400]]
    tensors, kept, _ = cache(enc, rows, device, rng)
    # targets in units of the training tokens' spread per channel, so a predictor starts at the average feature
    mean, spread = tensors[-1].mean((0, 1)), tensors[-1].std((0, 1)).clamp_min(1e-6)
    tensors[-1] = (tensors[-1] - mean) / spread
    prior = position_mean(tensors)
    model = Predictor()
    models = nn.ModuleList([model, copy.deepcopy(model)]).to(device)
    opt = torch.optim.AdamW(models.parameters(), lr=.001)
    for _ in range(1500):
        idx = torch.randint(len(kept), (16,)).to(device)
        opt.zero_grad(set_to_none=True)
        errors(models, *(t.index_select(0, idx) for t in tensors)).mean(0).sum().backward()
        opt.step()
    result = dict(status='complete', seed=17, steps=1500, train_views=len(kept), blank='constant across depths; rho undefined',
                  shape='Spearman vs visible RMS log error (oracle + smooth)', scale='Spearman vs |log multiplier|',
                  shuffled='cross-scene, matched visible log mean and std', visible_samples=64)
    for src in sources:
        dev = sorted(data.rows(src, 'dev'), key=lambda r: r['group'])
        held, kept_dev, donors = cache(enc, dev, device, rng, True)
        held[-1] = (held[-1] - mean) / spread
        result[src] = evaluate(models.eval(), (held, kept_dev, donors), dev, prior)
        print(src, result[src]['summary'])
    train.write(train.CAMPAIGN / 'experiments' / name / 'result.json', result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main(len(sys.argv), *sys.argv))
