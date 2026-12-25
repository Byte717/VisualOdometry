"""Shared loader for the review: reuses the scratch copy of truth_bound.py (inputs read from the repo, read-only)."""
import sys, os, gzip, json
import numpy as np
sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review/rerun')
import tb_copy as tb
RA = tb.RA

def data():
    D = tb.load()
    z = np.load(tb.NPZ)
    extra = {}
    for s in ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'HAMMER', 'DIODE', 'ETH3D']:
        m = z['ds'] == s
        extra[s] = dict(pl=z['pl'][m], fn=z['fn'][m])
    # gate1 ids in Table 4 order for ZEDD
    Z = json.load(gzip.open(tb.ODDS, 'rt'))
    for s, f in tb.G1.items():
        rec = {}
        for r in map(json.loads, gzip.open(os.path.join(RA, f'experiments/R2/gate1_records/{f}.jsonl.gz'), 'rt')):
            rec.setdefault(r['id'], {})[r['arm']] = (r['e_med'], r['scene'])
        ids = list(rec)
        mg = np.array([rec[i]['moge2/U'][0] for i in ids])
        e0 = np.array(Z['sets'][s]['e'])[0]
        order = [int(np.abs(mg - x).argmin()) for x in e0]
        extra[s] = dict(fn=np.array([ids[j] for j in order]), pl=np.array([rec[ids[j]]['moge2/U'][1] for j in order]))
    return D, extra

def place_means(P, place):
    return tb.place_means(P, place)

def eligible(s, names, group='U'):
    if group == 'U':
        return [i for i, nm in enumerate(names) if tb.camera(nm) == 'U' and not tb.excluded(s, nm)]
    if group == 'K':
        return [i for i, nm in enumerate(names) if tb.camera(nm) == 'K' and not tb.excluded(s, nm)]
    if group == 'V5':
        return [i for i, nm in enumerate(names) if tb.camera(nm) == 'U' and tb.verified_five(nm) and not tb.excluded(s, nm)]
    if group == 'V5both':
        return [i for i, nm in enumerate(names) if tb.verified_five(nm) and not tb.excluded(s, nm)]

def S_V(names, M):
    a, b = M[names.index('MoGe line')], M[names.index('Uni line')]
    cov = np.mean((a - a.mean()) * (b - b.mean()))
    V = (a.var() + b.var()) / 2
    return float(np.sqrt(max(cov, 0))), V, cov / V

def U_place(Ms, g, B=20000, alpha=.05):
    n = Ms.shape[1]; R = Ms.shape[0]
    idx = g.integers(n, size=(B, n))
    up = tb.boot_upper(Ms, idx, 1 - alpha / R)
    return float(up.min()), int(up.argmin())

def U_cluster(Ms, clusters, g, B=20000, alpha=.05):
    """clusters: array (n_places,) of cluster ids; redraw clusters with replacement, keep all their places, SD over places (equal weight)."""
    R = Ms.shape[0]
    labs = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in labs]
    k = len(labs)
    out = np.empty((R, B))
    for b in range(B):
        pick = g.integers(k, size=k)
        ii = np.concatenate([members[j] for j in pick])
        out[:, b] = Ms[:, ii].std(axis=1)
    up = np.quantile(out, 1 - alpha / R, axis=1)
    return float(up.min()), int(up.argmin())
