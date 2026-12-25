# Blind replicator N7_tableS8_a: shared data loading and bootstrap machinery.
# Written from the paper's stated method (draft 11, sections 3.1, S5, S8, S9) and the
# pre-run RULES files of X29/X29b/X29c/X29e (method details only).
import gzip
import json
import math
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
NPZ = ROOT + '/results/dimed_errors/errors_44runs.npz'
X22 = ROOT + '/results/x22/records.jsonl.gz'
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
C = 0.0407
MODELS5 = ['moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']
# 18 published runs of section 5.5 (U names; K adds _withK)
RUNS18 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2',
          'unidepth_v2', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro',
          'depthpro2_b', 'depthpro2_s', 'moge2_vitb', 'moge2_vits',
          'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits']


def place_label(ds, pl, fn):
    if ds == 'NYUv2':
        return int(fn) // 8
    if ds == 'DDAD':
        return int(fn.split('/')[1]) // 80
    return pl


def load(block_nyu=8, block_ddad=80):
    z = np.load(NPZ, allow_pickle=False)
    E, runs, ds, pl, fn = z['E'], list(z['runs']), z['ds'], z['pl'], z['fn']
    assert np.isfinite(E).all()
    cols = {}
    for j, r in enumerate(runs):
        cols['cut:' + str(r)] = E[:, j].copy()
    # whole photos (X22, frame W); DIODE keeps its published (cut) errors
    key = {(str(d), str(f)): i for i, (d, f) in enumerate(zip(ds, fn))}
    n = len(ds)
    whole = {}
    xplace = {}
    for m in MODELS5:
        for cam in 'UK':
            whole[(m, cam)] = np.full(n, np.nan)
    dup = 0
    with gzip.open(X22, 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r['frame'] != 'W' or r['cam'] not in 'UK' or r['model'] not in MODELS5:
                continue
            i = key[(r['set'], r['id'])]
            e = r['e']
            if e is None or not math.isfinite(e) or r['n'] < .99 * r['n_truth']:
                raise SystemExit('missing whole value %s' % r['id'])
            a = whole[(r['model'], r['cam'])]
            if not np.isnan(a[i]):
                dup += 1
            a[i] = e
            xplace[i] = r['place']
    assert dup == 0
    diode = ds == 'DIODE'
    for (m, cam), a in whole.items():
        run = m if cam == 'U' else m + '_withK'
        a[diode] = cols['cut:' + run][diode]
        assert np.isfinite(a).all(), (m, cam)
        cols['whole:%s_%s' % (m, cam)] = a
    labels = np.array([str(place_label(str(d), str(p), str(f))) for d, p, f in zip(ds, pl, fn)], dtype=object)
    # check our place labels against X22's stored place labels (same partition)
    for s in SETS:
        if s == 'DIODE':
            continue
        idx = np.where(ds == s)[0]
        a = [labels[i] for i in idx]
        b = [xplace[i] for i in idx]
        pa = {}
        for u, v in zip(a, b):
            pa.setdefault(u, set()).add(v)
        assert all(len(v) == 1 for v in pa.values()), s
        assert len(set(a)) == len(set(b)), s
    if block_nyu != 8 or block_ddad != 80:
        for i in range(n):
            if ds[i] == 'NYUv2':
                labels[i] = str(int(fn[i]) // block_nyu)
            elif ds[i] == 'DDAD':
                labels[i] = str(int(str(fn[i]).split('/')[1]) // block_ddad)
    # per set: place index per photo, number of photos per place
    sets = {}
    for s in SETS:
        idx = np.where(ds == s)[0]
        lab = labels[idx]
        u, inv = np.unique(lab.astype(str), return_inverse=True)
        cnt = np.bincount(inv)
        sets[s] = dict(idx=idx, inv=inv, P=len(u), cnt=cnt, labels=u)
    return dict(cols=cols, sets=sets, ds=ds, fn=fn, runs=runs)


def place_means(D, x):
    """x: per-photo values (len N). Returns dict set -> array of place means."""
    out = {}
    for s, S in D['sets'].items():
        v = x[S['idx']]
        out[s] = np.bincount(S['inv'], weights=v, minlength=S['P']) / S['cnt']
    return out


def draws(D, rng_for_set, B, row0=True):
    """Multinomial place counts per set, shape (B, P); row 0 = the data if row0."""
    W = {}
    for j, s in enumerate(SETS):
        P = D['sets'][s]['P']
        w = rng_for_set(j).multinomial(P, np.full(P, 1.0 / P), B).astype(np.float64)
        if row0:
            w[0] = 1.0
        W[s] = w
    return W


def set_scores(D, W, PM):
    """PM: dict colname -> dict set -> place means. Returns dict set -> (B, ncol) array, col order of PM."""
    names = list(PM)
    out = {}
    for s in SETS:
        P = D['sets'][s]['P']
        M = np.stack([PM[c][s] for c in names], axis=1)  # P x ncol
        out[s] = (W[s] @ M) / P
    return names, out


def seven(SS, names, col, sets):
    j = names.index(col)
    return np.mean([SS[s][:, j] for s in sets], axis=0)


def gain(SS, names, a, b, sets):
    return 100.0 * (1.0 - seven(SS, names, a, sets) / seven(SS, names, b, sets))


def ci(x, lo=2.5, hi=97.5, method='linear'):
    return np.percentile(x, lo, method=method), np.percentile(x, hi, method=method)


def cls(lo, hi):
    if lo > 0:
        return 'ahead'
    if hi < 0:
        return 'behind'
    return 'not shown'
