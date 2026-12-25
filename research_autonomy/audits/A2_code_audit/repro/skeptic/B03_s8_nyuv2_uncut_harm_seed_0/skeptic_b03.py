"""Skeptic recheck of B03 (audit A2): S8 'shown to do harm on NYUv2 (uncut, true camera) -30.5 [-69.9, -.3]'.

Independent code; does not import beside_constant.py, same_photos.py or the earlier repro script.
Reads only stored files (read-only):
  results/dimed_errors/errors_44runs.npz          (to define which photos are in the 191-photo pool)
  ../DepthModelMax_Research/.../cohort_v1.json    (sample_id -> (set, source frame))
  ../research_reset/experiments/E020_camera_consistency/records_<m>.jsonl  (uncut errors, full_K log_scale)
  results/r4_C1/verdict.json                      (the constant)
Quantity: gain = 100 * (1 - mean_places |e + c| / mean_places |e|), e = MoGe-2 ViT-L (normals) uncut, true camera,
places = NYUv2 blocks of 8 frames, places resampled with replacement inside the set.
(1) original: seed [20261224, 0], 10,000 multinomial draws, np.percentile 2.5/97.5;
(2) other seeds at 10,000 draws (how often the upper end is < 0);
(3) many draws with a different sampler (integer indices + bincount), the Monte Carlo limit of the interval.
usage: python skeptic_b03.py [millions_of_draws]
"""
import json
import os
import re
import sys
import time

import numpy as np

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *(['..'] * 5)))


def load():
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')
    ds, fn = z['ds'].astype(str), z['fn'].astype(str)
    ok = np.isfinite(z['E']).all(1)
    public = {(d, f) for d, f, o in zip(ds, fn, ok) if o}
    man = json.load(open(f'{RA}/../DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))['domains']
    setname = dict(nyu='NYUv2', kitti='KITTI', eth3d='ETH3D', diode_indoor='DIODE', diode_outdoor='DIODE')
    sid = {f'{d}_{x["index"]:03d}': (setname[d], x['source']) for d in man for x in man[d]['entries']}
    models = ['moge2_vitl', 'metricanything', 'foundationgeo', 'unidepthv2', 'moge2_vitb']
    recs = {}
    for m in models:
        recs[m] = {}
        with open(f'{RA}/../research_reset/experiments/E020_camera_consistency/records_{m}.jsonl') as f:
            for line in f:
                r = json.loads(line); recs[m][sid[r['sample_id']]] = r
    keys = [k for k in recs['moge2_vitl'] if k in public and all(k in recs[m] for m in models)]
    ny = [k for k in keys if k[0] == 'NYUv2']
    e = np.array([recs['moge2_vitl'][k]['full_K']['log_scale'] for k in ny])
    # block label as a string, as the paper's code does; np.unique then orders places as text ('100' < '12'),
    # which decides which place each multinomial column belongs to (it only matters for reproducing one seed)
    place = np.array([str(int(re.findall(r'\d+', k[1])[-1]) // 8) for k in ny])
    scene = np.array([recs['moge2_vitl'][k]['scene'] for k in ny])
    c = json.load(open(f'{RA}/results/r4_C1/verdict.json'))['shift']
    return len(keys), ny, e, place, scene, c


def place_means(e, place, c):
    u, j = np.unique(place, return_inverse=True)
    cnt = np.bincount(j).astype(float)
    a = np.bincount(j, np.abs(e)) / cnt          # mean |e| per place, old
    b = np.bincount(j, np.abs(e + c)) / cnt      # mean |e + c| per place, new
    return u, a, b


def gains(Wt, a, b):
    return 100 * (1 - (Wt @ b) / (Wt @ a))


def main(argc: int, *argv: str) -> int:
    mill = float(argv[1]) if argc > 1 else 4.0
    npool, ny, e, place, scene, c = load()
    u, a, b = place_means(e, place, c)
    n = len(u)
    print(f'pool {npool} photos; NYUv2 {len(ny)} photos in {n} places (blocks of 8); E020 scene labels agree with blocks: '
          f'{all(s == f"block{int(p):04d}" for s, p in zip(scene, place))}; constant {c:.6f}')
    g0 = gains(np.ones(n), a, b)
    print(f'point value: mean|e| {a.mean():.5f} -> mean|e+c| {b.mean():.5f}; gain {g0:.3f}%')

    # (1) original logic: places in text order (as printed); and, as a check that the order only reshuffles, numeric order
    W = np.random.default_rng([20261224, 0]).multinomial(n, np.full(n, 1 / n), 10000)
    g = gains(W, a, b)
    lo, hi = np.percentile(g, 2.5), np.percentile(g, 97.5)
    print(f'(1) seed [20261224,0], 10,000 draws, places in text order: {g0:.1f} [{lo:.1f}, {hi:.1f}]  (raw {g0:.3f} [{lo:.3f}, {hi:.3f}]); share of draws >= 0: {100*(g >= 0).mean():.2f}%')
    o = np.argsort(u.astype(int)); gn = gains(W, a[o], b[o])
    print(f'    same seed, places in numeric order: [{np.percentile(gn, 2.5):.1f}, {np.percentile(gn, 97.5):.1f}] (same distribution, another realisation)')

    # (2) other seeds, same draw count
    ends = []
    for s in range(1, 41):
        Ws = np.random.default_rng([777, s]).multinomial(n, np.full(n, 1 / n), 10000)
        ends.append(np.percentile(gains(Ws, a, b), 97.5))
    ends = np.array(ends)
    print(f'(2) 40 other seeds x 10,000 draws: upper end min {ends.min():.2f}, median {np.median(ends):.2f}, max {ends.max():.2f}, sd {ends.std(ddof=1):.2f}; '
          f'below 0 in {(ends < 0).sum()} of 40; printed as <= -0.05 (rounds to -0.x) in {(ends < -0.05).sum()} of 40')
    ends20 = []
    for s in range(1, 21):
        Ws = np.random.default_rng([20261224, s]).multinomial(n, np.full(n, 1 / n), 10000)
        ends20.append(np.percentile(gains(Ws, a, b), 97.5))
    ends20 = np.array(ends20)
    print(f'    seeds [20261224, 1..20]: upper end below 0 in {(ends20 < 0).sum()} of 20 (range {ends20.min():.2f} to {ends20.max():.2f})')

    # (3) many draws, different sampler: integer indices with replacement, then counts
    rng = np.random.default_rng(424242); total = int(mill * 1e6); chunk = 250000; out = []; t0 = time.time()
    while sum(len(x) for x in out) < total:
        idx = rng.integers(0, n, size=(chunk, n))
        Wc = np.bincount((np.arange(chunk)[:, None] * n + idx).ravel(), minlength=chunk * n).reshape(chunk, n).astype(float)
        out.append(gains(Wc, a, b))
    G = np.concatenate(out)[:total]
    p = (G >= 0).mean(); se = np.sqrt(p * (1 - p) / total)
    lo, hi = np.percentile(G, 2.5), np.percentile(G, 97.5)
    # sd of the 97.5% quantile across halves, as a rough check of its own noise
    h1, h2 = np.percentile(G[:total // 2], 97.5), np.percentile(G[total // 2:], 97.5)
    print(f'(3) {total:,} draws (integer sampler, seed 424242, {time.time()-t0:.0f} s): {g0:.1f} [{lo:.1f}, {hi:.1f}]  (raw [{lo:.3f}, {hi:.3f}]); '
          f'halves give upper ends {h1:.3f}, {h2:.3f}; share >= 0: {100*p:.3f}% +- {100*se:.3f}% ({(p-.025)/se:.1f} s.e. above 2.5%)')
    print(f'verdict: printed upper end {"<" if np.percentile(g, 97.5) < 0 else ">="} 0 at the paper seed; many-draw upper end {"<" if hi < 0 else ">="} 0')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
