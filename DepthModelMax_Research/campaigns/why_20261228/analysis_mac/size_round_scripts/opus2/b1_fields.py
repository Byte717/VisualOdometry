"""Cache every model's log depth on a 120 x 160 grid, so that all later questions are answered without running a model again.

    python b1_fields.py --sets arkit_dev,hypersim_dev,arkit,hypersim --models s0,s1,s2,t0,t1,c0,c1 --out fields_main.npz

Models: s0-s2 ours; t0, t1 ours with untouched photos ('still'); c0, c1 the MoGe-2 copy read through the fitted camera readout.
Training sets give one photo per room (the earlier copy sweep's choice).  Saved per photo: gt (log true depth, nan where unscored),
{m}_z (log predicted depth, camera guessed), {m}_df (log guessed / true focal), {m}_full (raw, shape, signed size on all pixels).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'opus'))
import common as C  # noqa: E402
import torch  # noqa: E402

from research_reset.match.variants_loss import ReferenceFit  # noqa: E402

RUNS = {**C.OURS, 't0': 'detail12_moge5_blur_all_still__long', 't1': 'detail12_moge5_blur_all_still_s1__long', **C.COPY}


def grid(x):
    """Every fourth pixel, from the third."""
    return x[..., 2::4, 2::4]


@torch.no_grad()
def log_depth(name, net, x):
    if name[0] == 'c':
        z, K = ReferenceFit._readout(x, net(x))
    else:
        field, K, _ = net(x)
        z = net._log_z(x, field, K)
    return z.clamp(-9, 9).float().cpu().numpy(), K[:, 0, 0].float().cpu().numpy()


def scores(z, depth):
    m = (depth >= .1) & (depth <= 20)
    e = z[m].astype(np.float64) - np.log(depth[m])
    s = np.median(e)
    return np.abs(np.exp(e) - 1).mean(), np.abs(np.exp(e - s) - 1).mean(), s


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv[1:])
    clock = C.Clock()
    names = a.models.split(',')
    nets = {m: C.E.model(RUNS[m]) for m in names}
    keep = {k: [] for k in ('source', 'id', 'group', 'fx', 'gt')}
    keep.update({'%s_%s' % (m, k): [] for m in names for k in ('z', 'df', 'full')})

    def run(chunk):
        x = C.tensor([p[3] for p in chunk])
        out = {m: log_depth(m, net, x) for m, net in nets.items()}
        for j, (source, pid, group, image, depth, K) in enumerate(chunk):
            ok = (depth >= .1) & (depth <= 20)
            if ok.sum() < 100:
                continue
            for k, v in zip(('source', 'id', 'group', 'fx'), (source, pid, group, K[0, 0] / image.shape[1])):
                keep[k].append(v)
            keep['gt'].append(grid(np.where(ok, np.log(np.maximum(depth, 1e-6)), np.nan)).astype(np.float16))
            for m in names:
                z, f = out[m]
                keep[m + '_z'].append(grid(z[j]).astype(np.float16))
                keep[m + '_df'].append(np.log(f[j] / K[0, 0]))
                keep[m + '_full'].append(scores(z[j], depth))

    for name in a.sets.split(','):
        photos = C.dev(name) if name.endswith('_dev') or name in ('nyu', 'ibims') else C.train(name, 1, seed=1)
        chunk, n = [], 0
        for pid, group, image, depth, K in photos:
            chunk.append((name, pid, group, image, depth, K))
            if len(chunk) == 8:
                run(chunk)
                chunk, n = [], n + 8
                if n % 200 == 0:
                    clock(name, n)
        if chunk:
            run(chunk)
        clock(name, 'done')
    np.savez(HERE / a.out, **{k: np.array(v) for k, v in keep.items()})
    src = np.array(keep['source'])
    for m in names:
        f, df = np.array(keep[m + '_full']), np.array(keep[m + '_df'])
        for name in a.sets.split(','):
            i = src == name
            print('%s %-13s n %3d raw %.4f shape %.4f size: mean %+.3f, mean abs %.3f; camera given %+.3f; focal %+.3f' % (
                m, name, i.sum(), f[i, 0].mean(), f[i, 1].mean(), f[i, 2].mean(), np.abs(f[i, 2]).mean(), (f[i, 2] - df[i]).mean(), df[i].mean()), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
