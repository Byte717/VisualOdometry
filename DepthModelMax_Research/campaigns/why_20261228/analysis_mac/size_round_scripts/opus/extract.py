"""Cache what the scene head sees and what it answers, for our seeds, on training and development photos.

    python extract.py --sets arkit,hypersim,arkit_dev,hypersim_dev --cond clean --models s0,s1,s2 [--per-room 8] --out clean.npz

cond: clean | flip | zZ (e.g. z0.99, centred zoom as training makes it) | aug (one draw of the training pipeline, blur included)
      | keep (the same colour, mirror and blur draws, but zoom exactly 1).
Saved per photo and model: pooled (768, what the scene head reads), scene (its 5 outputs), q (quantiles of log(pred / true), camera
guessed), df (log guessed / true fx; the known-camera error is q - df), extra (grid of last-layer tokens, 6 x 8 x 384, if --grid).
"""
import argparse

import common as C
import numpy as np
import torch
from sweep import zoomed

from research_reset.match.variants_twelve import soften


def variant(cond, image, depth, K, rng):
    """(image, depth, K, zoom)"""
    if cond == 'clean':
        return image, depth, K, 1.
    if cond == 'flip':
        K = K.copy()
        K[0, 2] = C.W - K[0, 2]
        return np.ascontiguousarray(image[:, ::-1]), np.ascontiguousarray(depth[:, ::-1]), K, 1.
    if cond.startswith('z'):
        z = float(cond[1:])
        return (*zoomed(image, depth, K, z), z)
    fx = K[0, 0]
    limits = (1.25, .8) if cond == 'aug' else (1., 1.)
    image, depth, K = C.E.data.augment(image, depth, K, rng, *limits)
    depth = np.where((depth >= .1) & (depth <= 20), depth, 0)
    return image, depth, K, float(K[0, 0] / fx)


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', required=True)
    ap.add_argument('--cond', default='clean')
    ap.add_argument('--models', default='s0,s1,s2')
    ap.add_argument('--per-room', type=int, default=None)
    ap.add_argument('--grid', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv[1:])
    clock, nets = C.Clock(), {m: C.E.model(C.OURS[m]) for m in a.models.split(',')}
    rng = np.random.default_rng([a.seed, 77])
    torch.manual_seed(a.seed)
    keep = {k: [] for k in ('source', 'id', 'group', 'fx', 'zoom', 'true')}
    keep.update({'%s_%s' % (m, k): [] for m in nets for k in ('pooled', 'scene', 'q', 'df') + (('grid',) if a.grid else ())})

    def run(chunk):
        x = C.tensor([p[3] for p in chunk])
        if a.cond in ('aug', 'keep'):
            x = soften(x.cpu()).to('mps')                           # area shrinking is not implemented on MPS
        done = {}
        for m, net in nets.items():
            tokens = {}
            hook = net.encoder.backbone.blocks[-1].register_forward_hook(lambda mod, i, o: tokens.update(x=o)) if a.grid else None
            field, est, pooled, scene = C.ours_forward(net, x)
            if hook:
                hook.remove()
                with torch.no_grad():
                    t = net.encoder.backbone.norm(tokens['x'])[:, 1:]
                    t = t.transpose(1, 2).reshape(len(chunk), 384, 30, 40)
                    grid = torch.nn.functional.adaptive_avg_pool2d(t.cpu(), (6, 8)).numpy().astype(np.float16)
            z = net._log_z(x, field, est).clamp(-9, 9).exp().float().cpu().numpy()
            done[m] = (z, est[:, 0, 0].float().cpu().numpy(), pooled.cpu().numpy(), scene.cpu().numpy(), grid if a.grid else None)
        for j, (source, pid, group, image, depth, K, zoom) in enumerate(chunk):
            q = {m: C.quant(done[m][0][j], depth) for m in nets}
            if any(v is None for v in q.values()):
                continue
            ok = (depth >= .1) & (depth <= 20)
            for k, v in zip(('source', 'id', 'group', 'fx', 'zoom', 'true'), (source, pid, group, K[0, 0] / image.shape[1], zoom, float(np.median(depth[ok])))):
                keep[k].append(v)
            for m in nets:
                keep[m + '_q'].append(q[m])
                keep[m + '_df'].append(np.log(done[m][1][j] / K[0, 0]))
                keep[m + '_pooled'].append(done[m][2][j].astype(np.float32))
                keep[m + '_scene'].append(done[m][3][j])
                if a.grid:
                    keep[m + '_grid'].append(done[m][4][j])

    chunk, n = [], 0
    for name in a.sets.split(','):
        photos = C.dev(name) if name.endswith('_dev') or name in ('nyu', 'ibims') else C.train(name, a.per_room)
        for pid, group, image, depth, K in photos:
            if image.shape[1] > C.W or (chunk and chunk[0][3].shape != image.shape):
                raise SystemExit('%s %s: this script expects photos of one size, at most 640 wide' % (name, image.shape))
            image, depth, K, zoom = variant(a.cond, image, depth, K, rng)
            chunk.append((name, pid, group, image, depth, K, zoom))
            if len(chunk) == 8:
                run(chunk)
                chunk, n = [], n + 8
                if n % 400 == 0:
                    clock(name, n)
    if chunk:
        run(chunk)
    np.savez(C.HERE / a.out, **{k: np.array(v) for k, v in keep.items()})
    src = np.array(keep['source'])
    for m in nets:
        q, df = np.array(keep[m + '_q']), np.array(keep[m + '_df'])
        s = np.median(q, 1)
        for name in a.sets.split(','):
            i = src == name
            clock(m, name, int(i.sum()), 'lean U %+.3f K %+.3f focal %+.3f |s| %.3f / %.3f raw %.4f / %.4f' % (
                s[i].mean(), (s - df)[i].mean(), df[i].mean(), np.abs(s[i]).mean(), np.abs((s - df)[i]).mean(), C.absrel(q[i]).mean(), C.absrel(q[i], -df[i]).mean()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
