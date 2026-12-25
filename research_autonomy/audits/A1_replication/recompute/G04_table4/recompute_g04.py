"""Blind recomputation of Table 4 (group G04_table4) of paper draft 10.

Method from the paper only (sections 3.1, 3.3, 3.4, 5.3 text under Table 4, S5).
Reads raw per-photo stores only:
  results/dimed_errors/errors_44runs.npz          (seven benchmarks, published runs)
  experiments/R2/gate1_records/{zedd,rellis,rellis_nocomp,fiord}.jsonl.gz (own runs)
Writes stats.json next to this file.
"""
import gzip
import itertools
import json
import math
import os

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
OUT = os.path.join(ROOT, 'audits/A1_replication/recompute/G04_table4')

# Lines of section 3.2, unknown camera.
MOGE_NPZ = ['moge2', 'metricanything_pointmap']
UNI_NPZ = ['unidepth_v2', 'unik3d']
MOGE_J = ['moge2/U', 'metricanything_pointmap/U']
UNI_J = ['unidepth_v2/U', 'unik3d/U']

N_SEEDS = 20
B = 1000
QLO, QHI = 2.5, 97.5
METHODS = ['linear', 'lower', 'higher', 'nearest', 'midpoint']


# ---------------------------------------------------------------- data
def place_means(place_keys, e_line):
    """Mean of per-photo line error within each place (photos equal within a place)."""
    keys = sorted(set(place_keys))
    idx = {k: i for i, k in enumerate(keys)}
    s = np.zeros(len(keys))
    n = np.zeros(len(keys))
    for k, v in zip(place_keys, e_line):
        s[idx[k]] += v
        n[idx[k]] += 1
    return keys, s / n, n


def load_npz_set(name):
    z = np.load(os.path.join(ROOT, 'results/dimed_errors/errors_44runs.npz'), allow_pickle=False)
    runs = [str(r) for r in z['runs']]
    m = z['ds'] == name
    E = z['E'][m]
    fn = [str(x) for x in z['fn'][m]]
    pl = [str(x) for x in z['pl'][m]]
    if name == 'NYUv2':          # blocks of 8 photo numbers (3.1)
        place = [int(f) // 8 for f in fn]
    elif name == 'DDAD':         # blocks of 80 frame numbers (3.1)
        place = [int(f.split('/')[1]) // 80 for f in fn]
    else:                        # stored place label (scan, scene, drive, photo)
        place = pl
    ea = E[:, [runs.index(r) for r in MOGE_NPZ]].mean(axis=1)
    eb = E[:, [runs.index(r) for r in UNI_NPZ]].mean(axis=1)
    keys, a, na = place_means(place, ea)
    _, b, _ = place_means(place, eb)
    return dict(name=name, n_photos=int(m.sum()), keys=[str(k) for k in keys], a=a, b=b, photos_per_place=na)


def load_jsonl_set(fname, name):
    recs = [json.loads(l) for l in gzip.open(os.path.join(ROOT, 'experiments/R2/gate1_records', fname + '.jsonl.gz'), 'rt')]
    by_arm = {}
    for r in recs:
        by_arm.setdefault(r['arm'], {})[r['id']] = (r['scene'], r['e_med'])
    ids = sorted(by_arm[MOGE_J[0]])
    for arm in MOGE_J + UNI_J:
        assert sorted(by_arm[arm]) == ids, ('photo ids differ between arms', arm)
        for i in ids:
            assert by_arm[arm][i][0] == by_arm[MOGE_J[0]][i][0]
    place = [by_arm[MOGE_J[0]][i][0] for i in ids]
    ea = np.array([np.mean([by_arm[arm][i][1] for arm in MOGE_J]) for i in ids])
    eb = np.array([np.mean([by_arm[arm][i][1] for arm in UNI_J]) for i in ids])
    keys, a, na = place_means(place, ea)
    _, b, _ = place_means(place, eb)
    return dict(name=name, n_photos=len(ids), keys=keys, a=a, b=b, photos_per_place=na)


# ---------------------------------------------------------------- statistics
def stats_from_counts(K, a, b, fixed_better):
    """K: (D, n) counts of each place in a draw (rows sum to n). Returns dict of arrays."""
    K = np.asarray(K, dtype=float)
    n = K.sum(axis=1)
    Sa = K @ a / n
    Sb = K @ b / n
    Saa = K @ (a * a) / n
    Sbb = K @ (b * b) / n
    Sab = K @ (a * b) / n
    avg = (a + b) / 2
    Svv = K @ (avg * avg) / n
    c = 2 * Sab / (Saa + Sbb)
    va = Saa - Sa ** 2
    vb = Sbb - Sb ** 2
    cab = Sab - Sa * Sb
    single = (K > 0).sum(axis=1) == 1
    with np.errstate(invalid='ignore', divide='ignore'):
        cp = 2 * cab / (va + vb)
    cp = np.where(single, np.nan, cp)
    rms_a, rms_b, rms_v = np.sqrt(Saa), np.sqrt(Sbb), np.sqrt(Svv)
    better_repick = 100 * (1 - rms_v / np.minimum(rms_a, rms_b))
    better_fixed = 100 * (1 - rms_v / (rms_a if fixed_better == 'a' else rms_b))
    return dict(c=c, c_place=cp, better=better_repick, better_fixed=better_fixed)


def point_stats(a, b):
    n = len(a)
    ma, mb = a.mean(), b.mean()
    c = 2 * np.mean(a * b) / (np.mean(a * a) + np.mean(b * b))
    ac, bc = a - ma, b - mb
    va, vb, cab = np.mean(ac * ac), np.mean(bc * bc), np.mean(ac * bc)
    cp = 2 * cab / (va + vb)
    s2 = cab                                     # = c_place * (va + vb) / 2
    s = math.sqrt(s2) if s2 >= 0 else float('nan')
    steady = min(math.sqrt(va), math.sqrt(vb))   # RMS place scatter of the steadier line
    rms_a, rms_b = math.sqrt(np.mean(a * a)), math.sqrt(np.mean(b * b))
    rms_v = math.sqrt(np.mean(((a + b) / 2) ** 2))
    better_line = 'a' if rms_a <= rms_b else 'b'
    better = 100 * (1 - rms_v / min(rms_a, rms_b))
    R = math.sqrt((np.mean(a * a) + np.mean(b * b)) / 2)
    return dict(n_places=n, mean_a=float(ma), mean_b=float(mb), c=float(c), c_place=float(cp),
                s=s, s2=float(s2), steady_scatter=steady, scatter_a=math.sqrt(va), scatter_b=math.sqrt(vb),
                dagger=bool(s > steady), rms_a=rms_a, rms_b=rms_b, rms_avg=rms_v, pooled_R=R,
                better_line='MoGe' if better_line == 'a' else 'Uni', better=float(better),
                cut_vs_pooled=100 * (1 - rms_v / R))


def bootstrap(a, b, fixed_better, set_index):
    n = len(a)
    per_seed = {k: [] for k in ['c', 'c_place', 'better', 'better_fixed']}
    for seed in range(N_SEEDS):
        rng = np.random.default_rng([20261224, set_index, seed])
        idx = rng.integers(0, n, size=(B, n))
        K = np.zeros((B, n))
        np.add.at(K, (np.repeat(np.arange(B), n), idx.ravel()), 1)
        st = stats_from_counts(K, a, b, fixed_better)
        for k in per_seed:
            v = st[k]
            nan = int(np.isnan(v).sum())
            per_seed[k].append((float(np.nanpercentile(v, QLO)), float(np.nanpercentile(v, QHI)), nan))
    out = {}
    for k, L in per_seed.items():
        lo = np.array([x[0] for x in L])
        hi = np.array([x[1] for x in L])
        out[k] = dict(lo=float(lo.mean()), hi=float(hi.mean()), lo_sd=float(lo.std(ddof=1)),
                      hi_sd=float(hi.std(ddof=1)), n_seeds=N_SEEDS, B=B,
                      nan_draws=int(sum(x[2] for x in L)))
    return out


def all_multisets(n):
    combos = list(itertools.combinations_with_replacement(range(n), n))
    K = np.zeros((len(combos), n), dtype=np.int64)
    for r, cmb in enumerate(combos):
        for i in cmb:
            K[r, i] += 1
    fact = [math.factorial(i) for i in range(n + 1)]
    W = np.array([fact[n] // math.prod(fact[k] for k in row) for row in K], dtype=np.int64)
    assert int(W.sum()) == n ** n
    return K, W


def weighted_percentile(values, weights, q, method):
    """numpy percentile (given method) of the list in which values[i] occurs weights[i] times."""
    ok = ~np.isnan(values)
    v = values[ok]
    w = weights[ok].astype(np.int64)
    o = np.argsort(v, kind='stable')
    v, w = v[o], w[o]
    C = np.cumsum(w)
    N = int(C[-1])

    def at(j):
        j = min(max(int(j), 0), N - 1)
        return float(v[np.searchsorted(C, j, side='right')])

    h = (N - 1) * q / 100.0
    f = math.floor(h)
    g = h - f
    if method == 'linear':
        x0, x1 = at(f), at(min(f + 1, N - 1))
        return x0 + g * (x1 - x0)
    if method == 'lower':
        return at(f)
    if method == 'higher':
        return at(math.ceil(h))
    if method == 'nearest':
        return at(int(np.around(h)))
    if method == 'midpoint':
        return (at(f) + at(math.ceil(h))) / 2
    raise ValueError(method)


def exact(a, b, fixed_better):
    n = len(a)
    K, W = all_multisets(n)
    st = stats_from_counts(K, a, b, fixed_better)
    out = {}
    for k in ['c', 'c_place', 'better', 'better_fixed']:
        v = st[k]
        nan_w = int(W[np.isnan(v)].sum())
        lo_alts = {m: weighted_percentile(v, W, QLO, m) for m in METHODS}
        hi_alts = {m: weighted_percentile(v, W, QHI, m) for m in METHODS}
        ones = np.ones_like(W)
        lo_u = {m: weighted_percentile(v, ones, QLO, m) for m in METHODS}
        hi_u = {m: weighted_percentile(v, ones, QHI, m) for m in METHODS}
        out[k] = dict(lo=lo_alts['linear'], hi=hi_alts['linear'], lo_alts=lo_alts, hi_alts=hi_alts,
                      n_ordered_draws=n ** n, n_multisets=len(W), nan_ordered_draws=nan_w,
                      unweighted_multisets=dict(lo=lo_u['linear'], hi=hi_u['linear'], lo_alts=lo_u, hi_alts=hi_u))
    return out


def self_test():
    """Check weighted_percentile against numpy on fully expanded draw lists (n = 4 and 5)."""
    rng = np.random.default_rng(1)
    for n in (4, 5):
        a, b = rng.normal(size=n), rng.normal(size=n)
        K, W = all_multisets(n)
        st = stats_from_counts(K, a, b, 'a')
        for k in ['c', 'c_place', 'better']:
            v = st[k]
            full = np.repeat(v, W)
            full = full[~np.isnan(full)]
            for m in METHODS:
                for q in (QLO, QHI):
                    x1 = weighted_percentile(v, W, q, m)
                    x2 = float(np.percentile(full, q, method=m))
                    assert abs(x1 - x2) < 1e-12, (n, k, m, q, x1, x2)
        # brute force over all ordered draws equals multiset weighting
        draws = np.array(list(itertools.product(range(n), repeat=n)))
        Kb = np.zeros((len(draws), n))
        for r, d in enumerate(draws):
            for i in d:
                Kb[r, i] += 1
        st2 = stats_from_counts(Kb, a, b, 'a')
        for m in METHODS:
            x1 = weighted_percentile(st['c'], W, QLO, m)
            x2 = float(np.percentile(st2['c'], QLO, method=m))
            assert abs(x1 - x2) < 1e-12
    return 'ok'


def main(argc: int, *argv: str) -> int:
    print('self test', self_test())
    sets = [
        ('iBims-1', load_npz_set('iBims-1')),
        ('DDAD', load_npz_set('DDAD')),
        ('HAMMER', load_npz_set('HAMMER')),
        ('FIORD', load_jsonl_set('fiord', 'FIORD')),
        ('ZEDD', load_jsonl_set('zedd', 'ZEDD')),
        ('NYUv2', load_npz_set('NYUv2')),
        ('DIODE', load_npz_set('DIODE')),
        ('ETH3D', load_npz_set('ETH3D')),
        ('RELLIS-3D', load_jsonl_set('rellis', 'RELLIS-3D')),
        ('KITTI', load_npz_set('KITTI')),
        ('RELLIS-3D_nocomp', load_jsonl_set('rellis_nocomp', 'RELLIS-3D_nocomp')),
    ]
    res = {}
    for si, (name, d) in enumerate(sets):
        a, b = d['a'], d['b']
        p = point_stats(a, b)
        p['n_photos'] = d['n_photos']
        p['photos_per_place_min'] = float(d['photos_per_place'].min())
        p['photos_per_place_max'] = float(d['photos_per_place'].max())
        fb = 'a' if p['better_line'] == 'MoGe' else 'b'
        if len(a) <= 10:
            iv = exact(a, b, fb)
            p['interval_kind'] = 'exact'
        else:
            iv = bootstrap(a, b, fb, si)
            p['interval_kind'] = 'bootstrap'
        p['intervals'] = iv
        p['place_a'] = [float(x) for x in a]
        p['place_b'] = [float(x) for x in b]
        p['place_keys'] = [str(k) for k in d['keys']]
        res[name] = p
        print(f"{name:18s} n={p['n_places']:4d} photos={p['n_photos']:5d} a={p['mean_a']:+.4f} b={p['mean_b']:+.4f} "
              f"c={p['c']:.4f} [{iv['c']['lo']:.4f},{iv['c']['hi']:.4f}] cp={p['c_place']:.4f} "
              f"[{iv['c_place']['lo']:.4f},{iv['c_place']['hi']:.4f}] s={p['s']:.4f} steady={p['steady_scatter']:.4f} "
              f"dag={p['dagger']} better={p['better']:.2f} [{iv['better']['lo']:.2f},{iv['better']['hi']:.2f}] "
              f"({p['better_line']})", flush=True)
    with open(os.path.join(OUT, 'stats.json'), 'w') as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
