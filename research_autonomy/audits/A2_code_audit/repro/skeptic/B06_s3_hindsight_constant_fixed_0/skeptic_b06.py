"""Skeptic check of B06 (S3, N230): gain of the best constant in hindsight, fixed constant vs. constant fitted again in every draw.
Independent of c1_score.py and of the earlier repro scripts: own reading of the panel rows, own place keys, own weighted median,
own bootstrap. The draws are made to follow the same generator sequence as c1_score.compare (default_rng(0), one
integers(n, size=(N, n)) call per set in the order of SETS, places sorted by key) so that the fixed-constant ends can be
compared with the stored ones; other seeds are added to measure the Monte Carlo noise of the ends.
usage: python skeptic_b06.py"""
import json
import os
import re

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../..'))
RUNS = [f'{ROOT}/results/r4_C1/runs/b{j}/panel' for j in range(3)]
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
N = 10000


def place(s, r):
    i = r['id']
    if s == 'NYUv2':
        return str(int(i) // 8)
    if s == 'DDAD':
        return str(int(i.split('/')[1]) // 80)
    if s == 'DIODE':
        return '/'.join(i.split('/')[1:4])
    if s == 'HAMMER':
        return re.match(r'scene\d+', i).group(0)
    return r['scene']


def load():
    """per set: e_old per photo (checked equal over the three runs), integer place index per photo (places sorted by key)."""
    out = []
    for s in SETS:
        per_run = []
        for p in RUNS:
            per_run.append({r['id']: r for r in map(json.loads, open(f'{p}/{s}.jsonl')) if r['v'] == 0})
        assert all(d.keys() == per_run[0].keys() for d in per_run)
        ids = list(per_run[0])
        e = np.array([per_run[0][i]['e_old'] for i in ids])
        for d in per_run[1:]:
            assert np.allclose([d[i]['e_old'] for i in ids], e, atol=1e-12)
        keys = [place(s, per_run[0][i]) for i in ids]
        uk = sorted(set(keys))
        pl = np.array([uk.index(k) for k in keys])
        out.append((s, e, pl, len(uk)))
    return out


def wmedian_rows(v_sorted, W_sorted):
    """lower weighted median per row: first sorted value where the running weight reaches half of the row total."""
    c = np.cumsum(W_sorted, 1)
    j = np.argmax(c >= c[:, -1:] / 2, 1)
    return v_sorted[j]


def wmedian_mid_rows(v_sorted, W_sorted):
    """midpoint of the lower and the upper weighted median (another valid L1 minimiser choice)."""
    c = np.cumsum(W_sorted, 1); h = c[:, -1:] / 2
    lo = np.argmax(c >= h, 1)
    hi = np.argmax(c > h * (1 + 1e-12), 1)
    return (v_sorted[lo] + v_sorted[hi]) / 2


def run(data, seed, chunk=1000, mid=False):
    g = np.random.default_rng(seed)
    draws = [g.integers(n, size=(N, n)) for (_, _, _, n) in data]       # same call sequence as compare(), seeds=False
    e = np.concatenate([d[1] for d in data]); P = len(e)
    # full-data photo weights: set 1/7, place 1/n_places, photo 1/photos in its place
    base, mult_parts = [], []
    for k, (s, es, pl, n) in enumerate(data):
        cnt = np.bincount(pl, minlength=n)
        base.append(1 / len(data) / n / cnt[pl])
        M = np.zeros((N, n)); rows = np.repeat(np.arange(N), n); np.add.at(M, (rows, draws[k].ravel()), 1)   # multiplicity of each place per draw
        mult_parts.append(M[:, pl])                                       # N x photos of this set
    base = np.concatenate(base)
    v = -e; o = np.argsort(v, kind='stable'); vs = v[o]
    q_full = (lambda c: vs[np.argmax(c >= c[-1] / 2)])(np.cumsum(base[o]))
    gain_fixed, gain_refit, qs = np.empty(N), np.empty(N), np.empty(N)
    for a in range(0, N, chunk):
        W = np.concatenate([m[a:a+chunk] for m in mult_parts], 1) * base[None, :]   # photo weights in each draw; every set sums to 1/7
        q = (wmedian_mid_rows if mid else wmedian_rows)(vs, W[:, o]); qs[a:a+chunk] = q
        A = W @ np.abs(e)
        Bf = W @ np.abs(e + q_full)
        Br = (W * np.abs(e[None, :] + q[:, None])).sum(1)
        gain_fixed[a:a+chunk] = 100 * (1 - Bf / A); gain_refit[a:a+chunk] = 100 * (1 - Br / A)
    A0 = base @ np.abs(e); point = 100 * (1 - (base @ np.abs(e + q_full)) / A0)
    return q_full, point, np.percentile(gain_fixed, [2.5, 97.5]), np.percentile(gain_refit, [2.5, 97.5]), qs, (gain_refit >= gain_fixed - 1e-9).mean()


def main(argc: int, *argv: str) -> int:
    data = load()
    print('photos', sum(len(d[1]) for d in data), {d[0]: (len(d[1]), d[3]) for d in data})
    stored = json.load(open(f'{ROOT}/results/r4_C1/verdict.json'))
    print('stored verdict.json best_constant %.6f best_constant_alone gain %s' % (stored['best_constant'], np.round(stored['best_constant_alone']['gain'], 3).tolist()))
    for seed in [0, 1, 2, 3, 4]:
        q, pt, fx, rf, qs, share = run(data, seed)
        print(f'seed {seed}: q_full {q:.6f} point {pt:.3f} | fixed q [{fx[0]:.3f}, {fx[1]:.3f}] -> printed [{fx[0]:.1f}, {fx[1]:.1f}] | '
              f'refit q [{rf[0]:.3f}, {rf[1]:.3f}] -> printed [{rf[0]:.1f}, {rf[1]:.1f}] | refit q range [{qs.min():.4f}, {qs.max():.4f}] | refit >= fixed in {100*share:.1f}% of draws')
    q, pt, fx, rf, qs, share = run(data, 0, mid=True)
    print(f'seed 0, midpoint weighted median for the refit: refit q [{rf[0]:.3f}, {rf[1]:.3f}] -> printed [{rf[0]:.1f}, {rf[1]:.1f}]')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
