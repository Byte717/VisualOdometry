"""Blind recomputation, audit A1, group G14b_misc.

Reads only raw per-unit files (see NOTES.md) and writes values.json in this folder.
Run: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I recompute_g14b.py
"""
import gzip
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import norm

RA = os.path.join(ROOT, 'research_autonomy')  # ROOT, BUNDLE, OUT_DIR come from run.py
OUT = {}


def put(k, v):
    OUT[k] = v
    print(k, v)


# ---------------------------------------------------------------- arithmetic
put('L75.2', {'near_pct_exact': 100 * (1 - math.exp(-0.10)),
              'ratio_minus_1_pct': 100 * (math.exp(-0.10) - 1),
              'first_order_pct': 10.0})
for c, key in [(0.0, 'L111.2'), (0.15, 'L111.4'), (0.50, 'L111.6')]:
    put(key, 100 * (1 - math.sqrt((1 + c) / 2)))
a = np.array([.10, -.05, .20])
b = np.array([.08, .02, .15])
mab, ma2, mb2 = (a * b).mean(), (a * a).mean(), (b * b).mean()
c = 2 * mab / (ma2 + mb2)
R = math.sqrt((ma2 + mb2) / 2)
rms_avg = math.sqrt((((a + b) / 2) ** 2).mean())
rms_b = math.sqrt(mb2)
put('L113.7', mab)
put('L113.8', ma2)
put('L113.9', mb2)
put('L113.10', c)
put('L113.11', 100 * (1 - math.sqrt((1 + c) / 2)))
put('L113.11_check_rms', 100 * (1 - rms_avg / R))
put('L113.11_from_rounded_c', 100 * (1 - math.sqrt((1 + 0.90) / 2)))
put('L113.12', R)
put('L113.13', rms_avg)
put('L113.14', rms_b)
put('L113.15', 100 * (rms_avg / rms_b - 1))
put('L465.4', 100 * (math.exp(0.067) - 1))
put('L465.5', 100 * (math.exp(0.056) - 1))

# ---------------------------------------------------------------- DIMED file: counts, S2 bound
z = np.load(os.path.join(RA, 'results/dimed_errors/errors_44runs.npz'))
E, runs, ds, pl, fn = z['E'], list(z['runs']), z['ds'], z['pl'], z['fn']
put('L141.1', int(E.shape[0]))
per_set = {d: int((ds == d).sum()) for d in sorted(set(ds.tolist()))}
put('photos_per_set', per_set)
# place check against Table 4
places = {}
for d in per_set:
    m = ds == d
    if d == 'NYUv2':
        places[d] = len({int(f) // 8 for f in fn[m]})
    elif d == 'DDAD':
        places[d] = len({int(f.split('/')[1]) // 80 for f in fn[m]})
    else:
        places[d] = len(set(pl[m].tolist()))
put('places_per_set_paper_rule', places)
put('places_per_set_stored_labels', {d: len(set(pl[ds == d].tolist())) for d in per_set})

m = ds == 'NYUv2'
put('L465.1', int(m.sum()))


def bound(sfx):
    A = (E[m, runs.index('moge2' + sfx)] + E[m, runs.index('metricanything_pointmap' + sfx)]) / 2
    B = (E[m, runs.index('unidepth_v2' + sfx)] + E[m, runs.index('unik3d' + sfx)]) / 2
    mp = ((A - A.mean()) * (B - B.mean())).mean()
    # alternative: NYUv2 places = blocks of 8, photos equal within place, places equal
    blk = np.array([int(f) // 8 for f in fn[m]])
    ub = np.unique(blk)
    Ap = np.array([A[blk == u].mean() for u in ub])
    Bp = np.array([B[blk == u].mean() for u in ub])
    mpp = ((Ap - Ap.mean()) * (Bp - Bp.mean())).mean()
    # alternative: uncentred mean product
    mpu = (A * B).mean()
    return {'mean_product': mp, 'root': math.sqrt(mp) if mp > 0 else None,
            'root_places_blocks8': math.sqrt(mpp) if mpp > 0 else None,
            'root_uncentred': math.sqrt(mpu) if mpu > 0 else None,
            'mean_a': A.mean(), 'mean_b': B.mean()}


put('L465.2', bound(''))
put('L465.3', bound('_withK'))

# ---------------------------------------------------------------- X22: sets behind the 179 cut photos
rows22 = [json.loads(l) for l in gzip.open(os.path.join(RA, 'results/x22/records.jsonl.gz'), 'rt')]
cut = {(r['set'], r['id']) for r in rows22 if r['frame'] == 'L'}
cnt = defaultdict(int)
for s, _ in cut:
    cnt[s] += 1
put('L354.w2', {'n_cut_photos': len(cut), 'n_sets': len(cnt), 'per_set': dict(cnt)})

# ---------------------------------------------------------------- K50 networks
k50 = os.path.join(RA, 'results/x8/K50')
k50p = os.path.join(BUNDLE, 'G14b_misc/K50')  # untracked predictions
nets = sorted(f[:-9] for f in os.listdir(k50p) if f.endswith('_pred.npz'))
srcs = {}
for n in nets:
    fit = json.load(open(os.path.join(k50, n + '_fit.json')))
    srcs[n] = sorted(k for k in fit['constant'] if k != 'macro')
put('L457.w1', {'networks': nets, 'n': len(nets)})
put('L457.w2', {'sources': srcs, 'n_sources_siglip2_B': len(srcs['siglip2_B'])})

# share b/a from p = c_set + a t + b E, inside sets
k3 = [json.loads(l) for l in open(os.path.join(BUNDLE, 'G14b_misc/raw/K3_per_image.jsonl'))]
pz = np.load(os.path.join(k50p, 'siglip2_B_pred.npz'))
assert list(pz['id']) == [r['id'] for r in k3]
P = pz['p'].astype(np.float64).mean(0)
T = np.array([r['ln_depth_true'] for r in k3])
EE = np.array([r['e_ens'] for r in k3])
fam = np.array([r['family'] for r in k3])
scn = np.array([r['family'] + '|' + r['scene'] for r in k3])
sets = sorted(set(fam.tolist()))
put('K50_counts', {'photos': len(k3), 'places': len(set(scn.tolist())), 'sets': len(sets)})

# photo index lists per place, places per set
set_places = []
for s in sets:
    pls = sorted(set(scn[fam == s].tolist()))
    set_places.append([np.where(scn == q)[0] for q in pls])


def share_from_counts(counts_per_set, mode):
    """counts_per_set: list (per set) of arrays of multiplicity per place."""
    X1 = []; X2 = []; Y = []; W = []
    for si, (pls, cts) in enumerate(zip(set_places, counts_per_set)):
        idx = []; w = []
        npl = cts.sum()
        for ph, k in zip(pls, cts):
            if k == 0:
                continue
            if mode == 'paper':        # photos equal in place, places equal in set, sets equal
                ww = k / (len(ph) * npl)
            elif mode == 'photos':     # every photo equal (ordinary least squares)
                ww = k * 1.0
            elif mode == 'places_pooled':  # photos equal in place, every place equal over all sets
                ww = k / len(ph)
            idx.append(ph); w.append(np.full(len(ph), ww))
        idx = np.concatenate(idx); w = np.concatenate(w)
        ws = w / w.sum()
        for v, L in [(P, Y), (T, X1), (EE, X2)]:
            vv = v[idx]
            L.append(vv - (ws * vv).sum())
        W.append(w)
    Y = np.concatenate(Y); X1 = np.concatenate(X1); X2 = np.concatenate(X2); W = np.concatenate(W)
    X = np.stack([X1, X2], 1)
    XtW = X.T * W
    coef = np.linalg.solve(XtW @ X, XtW @ Y)
    return coef[1] / coef[0], coef


res = {}
for mode in ['paper', 'photos', 'places_pooled']:
    full = [np.ones(len(p), dtype=np.int64) for p in set_places]
    pt, coef = share_from_counts(full, mode)
    los = []; his = []
    for seed in range(10):
        rng = np.random.default_rng(1000 + seed)
        vals = np.empty(1000)
        for bi in range(1000):
            cts = [rng.multinomial(len(p), np.full(len(p), 1.0 / len(p))) for p in set_places]
            vals[bi] = share_from_counts(cts, mode)[0]
        los.append(np.percentile(vals, 2.5)); his.append(np.percentile(vals, 97.5))
    res[mode] = {'point': pt, 'a': coef[0], 'b': coef[1],
                 'lo': float(np.mean(los)), 'lo_sd': float(np.std(los, ddof=1)),
                 'hi': float(np.mean(his)), 'hi_sd': float(np.std(his, ddof=1)), 'n_seeds': 10, 'B': 1000}
put('L457.1', res)

# ---------------------------------------------------------------- S5 power, Table 1 records
z975, z80 = norm.ppf(0.975), norm.ppf(0.80)
z95 = norm.ppf(0.95)
K2 = (z975 + z80) ** 2
K1 = (z95 + z80) ** 2
assumed = {}
for sd in [0.15, 0.25, 0.40]:
    assumed[str(sd)] = {'two_sided': K2 * (sd / 0.05) ** 2, 'one_sided': K1 * (sd / 0.05) ** 2}
put('L524_assumed', assumed)

recs = {}
for s, f in [('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')]:
    for l in gzip.open(os.path.join(RA, 'experiments/R2/gate1_records', f + '.jsonl.gz'), 'rt'):
        q = json.loads(l)
        recs[(s, q['scene'], q['id'], q['arm'])] = q['e_med']


def place_means(s, arm):
    d = defaultdict(list)
    for (ss, sc, i, a_), v in recs.items():
        if ss == s and a_ == arm:
            d[sc].append(abs(v))
    keys = sorted(d)
    return keys, np.array([np.mean(d[k]) for k in keys])


power = {}
pooled = {}
for ref in ['metricanything_pointmap/U', 'unik3d/U']:
    all_d = []; all_r = []
    for s in ['ZEDD', 'RELLIS-3D', 'FIORD']:
        k1, mr = place_means(s, ref)
        k2, me = place_means(s, 'ensemble/U')
        assert k1 == k2
        dd = mr - me
        sd = dd.std(ddof=1)
        cv_ref = sd / mr.mean()
        cv_both = sd / ((mr.mean() + me.mean()) / 2)
        power[f'{s} vs {ref}'] = {'places': len(dd), 'sd_over_mean_ref': cv_ref,
                                   'n_two_sided': K2 * (cv_ref / 0.05) ** 2,
                                   'n_one_sided': K1 * (cv_ref / 0.05) ** 2,
                                   'n_two_sided_mean_both': K2 * (cv_both / 0.05) ** 2,
                                   'gain_pct': 100 * (1 - me.mean() / mr.mean())}
        all_d.append(dd); all_r.append(mr)
    dd = np.concatenate(all_d); mr = np.concatenate(all_r)
    cv = dd.std(ddof=1) / mr.mean()
    pooled[ref] = {'places': len(dd), 'sd_over_mean_ref': cv, 'n_two_sided': K2 * (cv / 0.05) ** 2}
put('L524_power_per_set', power)
put('L524_power_pooled_places', pooled)
vals = [v['n_two_sided'] for v in power.values()]
put('L524_range_two_sided', [min(vals), max(vals)])
vals1 = [v['n_one_sided'] for v in power.values()]
put('L524_range_one_sided', [min(vals1), max(vals1)])
valsb = [v['n_two_sided_mean_both'] for v in power.values()]
put('L524_range_two_sided_mean_both', [min(valsb), max(valsb)])

with open(os.path.join(OUT_DIR, 'work', 'values.json'), 'w') as fh:
    json.dump(OUT, fh, indent=1, default=float)
