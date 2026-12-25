"""G02_sec55_cut part 2: per-set gains of the constant (cut published, whole x22, three later sets),
exact enumerations for sets with <= 10 places, arithmetic rows. Written by the blind replicator."""
import gzip
import itertools
import json
import math
import zlib
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut')
from engine import ROOT, load_npz, place_labels, draws  # noqa: E402

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut'
SEEDS = list(range(1, 11))
B = 1000
K = 0.0407
res = {}


def place_means(e, places):
    u, inv = np.unique(places, return_inverse=True)
    n = np.bincount(inv).astype(float)
    return np.bincount(inv, weights=np.abs(e)) / n, len(u)


def boot_gain_one_set(ea, er, places, tag):
    """gain of a over r on one set, places equal, photos equal within place."""
    Aa, P = place_means(ea, places)
    Ar, _ = place_means(er, places)
    pt = 100 * (1 - Aa.mean() / Ar.mean())
    los, his = [], []
    for sd in SEEDS:
        rng = np.random.default_rng([sd, 99, zlib.crc32(tag.encode())])
        C = draws(P, B, rng)
        g = 100 * (1 - (C @ Aa) / (C @ Ar))
        los.append(np.percentile(g, 2.5)); his.append(np.percentile(g, 97.5))
    out = dict(point=float(pt), lo=float(np.mean(los)), hi=float(np.mean(his)), lo_sd=float(np.std(los, ddof=1)),
               hi_sd=float(np.std(his, ddof=1)), n_seeds=len(SEEDS), B=B, P=int(P))
    if P <= 10:
        out['exact'] = exact_gain(Aa, Ar)
    return out


def compositions(n, k):
    # all k-tuples of non-negative ints summing to n
    for c in itertools.combinations(range(n + k - 1), k - 1):
        prev = -1
        out = []
        for x in c:
            out.append(x - prev - 1); prev = x
        out.append(n + k - 1 - prev - 1)
        yield out


def exact_gain(Aa, Ar):
    """all P^P ordered redraws, grouped as compositions with multinomial counts; numpy-style percentiles
    computed on the full ordered sample (N = P^P)."""
    P = len(Aa)
    vals, mult = [], []
    fP = math.factorial(P)
    for c in compositions(P, P):
        c = np.array(c, float)
        m = fP
        for x in c:
            m //= math.factorial(int(x))
        vals.append(100 * (1 - (c @ Aa) / (c @ Ar)))
        mult.append(m)
    vals = np.array(vals); mult = np.array(mult, dtype=np.int64)
    o = np.argsort(vals, kind='stable'); vals = vals[o]; mult = mult[o]
    N = int(mult.sum()); assert N == P ** P
    cum = np.cumsum(mult)   # cum[i] = number of samples with index <= ... ; sample index j (0-based) has value vals[searchsorted(cum, j+1)]

    def at(j):
        return vals[np.searchsorted(cum, j + 1)]

    out = {}
    for q, name in [(0.025, 'lo'), (0.975, 'hi')]:
        h = (N - 1) * q
        lo_i, hi_i = math.floor(h), math.ceil(h)
        vlo, vhi = at(lo_i), at(hi_i)
        d = {'linear': float(vlo + (h - lo_i) * (vhi - vlo)), 'lower': float(vlo), 'higher': float(vhi),
             'nearest': float(at(int(round(h)))), 'midpoint': float((vlo + vhi) / 2)}
        out[name] = d
    return out


# ------------------------------------------------ published cut photos (npz), unknown and true camera
E, runs, ds, pl, fn = load_npz()
R = {r: i for i, r in enumerate(runs)}
lab = place_labels(ds, pl, fn, 'std')
pub = {}
for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']:
    m = ds == s
    pub[s] = {}
    for cam, name in [('U', 'moge2'), ('K', 'moge2_withK')]:
        e = E[m, R[name]]
        pub[s][cam] = boot_gain_one_set(e + K, e, lab[m], 'pub' + s + cam)
res['perset_published'] = pub

# ------------------------------------------------ three later sets, our runs (gate1 records), moge2/K and moge2/U
later = {}
for fam, f in [('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('RELLIS-3D_nocomp', 'rellis_nocomp'), ('FIORD', 'fiord')]:
    rows = [json.loads(l) for l in gzip.open(ROOT + '/experiments/R2/gate1_records/%s.jsonl.gz' % f, 'rt')]
    later[fam] = {}
    for cam in ['U', 'K']:
        rr = sorted([r for r in rows if r['arm'] == 'moge2/' + cam], key=lambda r: r['id'])
        e = np.array([r['e_med'] for r in rr]); places = np.array([r['scene'] for r in rr])
        g = boot_gain_one_set(e + K, e, places, 'later' + fam + cam)
        g['n_photos'] = len(rr)
        g['mean_abs_e_places'] = float(place_means(e, places)[0].mean())
        later[fam][cam] = g
res['perset_later'] = later

# ------------------------------------------------ whole photos, our run (x22 records), moge2 W/U
rows = [json.loads(l) for l in gzip.open(ROOT + '/results/x22/records.jsonl.gz', 'rt')]
x22 = defaultdict(list)
for r in rows:
    if r['model'] == 'moge2' and r['frame'] == 'W':
        x22[(r['set'], r['cam'])].append(r)
whole = {}
for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']:
    whole[s] = {}
    for cam in ['U', 'K']:
        rr = sorted(x22[(s, cam)], key=lambda r: r['id'])
        e = np.array([r['e'] for r in rr])
        if s == 'NYUv2':
            places = np.array([str(int(r['id']) // 8) for r in rr])
        elif s == 'DDAD':
            places = np.array([str(int(r['id'].split('/')[1]) // 80) for r in rr])
        else:
            places = np.array([r['place'] for r in rr])
        # check our places against the record's own 'place' field
        agree = all(str(p) == str(r['place']) for p, r in zip(places, rr))
        g = boot_gain_one_set(e + K, e, places, 'whole' + s + cam)
        g['n_photos'] = len(rr); g['place_field_agrees'] = bool(agree)
        whole[s][cam] = g
res['perset_whole_x22'] = whole

# ------------------------------------------------ arithmetic rows
ar = {}
# L351.7/.8: average ray-vs-axis difference on DIODE photos, 1024 x 768
W, H = 1024, 768
u = np.arange(W) + 0.5; v = np.arange(H) + 0.5
for fx, fy in [(1321, 1321), (1336, 1321), (1336, 1336), (886.81, 927.06)]:
    x = (u - W / 2) / fx; y = (v - H / 2) / fy
    r2 = x[None, :] ** 2 + y[:, None] ** 2
    ratio = np.sqrt(1 + r2)
    ar['ray_axis_%s_%s' % (fx, fy)] = {'mean_ratio_minus_1_pct': float(100 * (ratio.mean() - 1)),
                                       'mean_ln_ratio_pct': float(100 * np.log(ratio).mean()),
                                       'median_ratio_minus_1_pct': float(100 * (np.median(ratio) - 1)),
                                       'corner_ratio_minus_1_pct': float(100 * (ratio.max() - 1)),
                                       'mean_1_minus_inv_pct': float(100 * (1 - (1 / ratio).mean()))}
# L536.2: width shortfall
ar['shortfall_1_minus_1321_over_1336_pct'] = 100 * (1 - 1321 / 1336)
ar['shortfall_1336_over_1321_minus_1_pct'] = 100 * (1336 / 1321 - 1)
ar['shortfall_ln_pct'] = 100 * math.log(1336 / 1321)
res['arith'] = ar

with open(OUT + '/raw_results2.json', 'w') as f:
    json.dump(res, f, indent=1)
print('done')
