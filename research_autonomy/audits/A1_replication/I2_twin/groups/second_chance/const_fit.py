"""Second-chance A1 replicator: the constant at the 165 stop places.
Reads results/r4_C1/runs/b0/gate.jsonl (per-view MoGe-2 errors e_old, role stop) and a copy of the
iLab record results/r4/c1/dry/norm.jsonl (per-view e at the reduced and enorm at the normal setting).
Tries the plausible fit criteria (the paper does not state it) on the reduced-setting errors to see
which gives the printed .0407, then applies the same criterion to the normal-setting errors.
"""
import os
import json, sys, collections
import numpy as np

GATE = os.path.join(os.environ['A1_ROOT'], 'research_autonomy', 'results', 'r4_C1', 'runs', 'b0', 'gate.jsonl')
NORM = os.path.join(os.environ['A1_BUNDLE'], 'second_chance', 'c1_dry', 'norm.jsonl')


def wmedian(x, w):
    o = np.argsort(x); x = x[o]; w = w[o]
    cw = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(cw, 0.5)])


def fits(recs, key):
    """recs: list of dicts with family, scene, key. Return dict criterion -> c (added to ln depth)."""
    e = np.array([r[key] for r in recs]); fam = [r['family'] for r in recs]; sc = [(r['family'], r['scene']) for r in recs]
    out = {}
    out['-mean e, views equal'] = -e.mean()
    out['-median e, views equal'] = -np.median(e)
    # place equal
    P = collections.defaultdict(list)
    for x, s in zip(e, sc): P[s].append(x)
    pe = np.array([np.mean(v) for v in P.values()]); pf = [s[0] for s in P]
    out['-mean e, places equal'] = -pe.mean()
    out['-median of place means'] = -np.median(pe)
    # family equal, views equal within family
    F = collections.defaultdict(list)
    for x, f in zip(e, fam): F[f].append(x)
    out['-mean e, families equal (views within)'] = -np.mean([np.mean(v) for v in F.values()])
    FP = collections.defaultdict(list)
    for (f, s), v in P.items(): FP[f].append(np.mean(v))
    out['-mean e, families equal (places within)'] = -np.mean([np.mean(v) for v in FP.values()])
    # L1 fits: minimise mean |e + c| under several weightings (weighted median)
    w_view_fam = np.array([1.0 / (len(F[f]) * len(F)) for f in fam])
    out['L1 views equal'] = -np.median(e)
    out['L1 families equal (views within)'] = -wmedian(e, w_view_fam)
    cnt = collections.Counter(sc)
    w_view_place = np.array([1.0 / cnt[s] for s in sc])
    out['L1 places equal (views within)'] = -wmedian(e, w_view_place)
    nplace_f = collections.Counter(f for f, s in P)
    w_fpv = np.array([1.0 / (cnt[s] * nplace_f[s[0]] * len(F)) for s in sc])
    out['L1 families equal (places, views within)'] = -wmedian(e, w_fpv)
    # grid search on macro of family mean |e + c| (the early-stopping 'macro' form)
    grid = np.arange(-0.2, 0.2, 0.00001)
    def macro_views(c):
        return np.mean([np.mean(np.abs(np.array(v) + c)) for v in F.values()])
    def macro_places(c):
        return np.mean([np.mean([np.mean(np.abs(np.array(P[s]) + c)) for s in P if s[0] == f]) for f in F])
    # coarse then fine
    for name, fn in (('min macro family mean|e+c| (views within)', macro_views),
                     ('min macro family mean|e+c| (places, views within)', macro_places)):
        g1 = np.arange(-0.2, 0.2, 0.001); v1 = [fn(c) for c in g1]; c0 = g1[int(np.argmin(v1))]
        g2 = np.arange(c0 - 0.002, c0 + 0.002, 0.00001); v2 = [fn(c) for c in g2]
        out[name] = float(g2[int(np.argmin(v2))])
    return {k: float(v) for k, v in out.items()}


def main(argc, *argv):
    g = [json.loads(l) for l in open(GATE) if l.strip()]
    stop = [r for r in g if r['role'] == 'stop']
    stop0 = [r for r in stop if r['v'] == 0]
    norm = [json.loads(l) for l in open(NORM) if l.strip()]
    nstop = [r for r in norm if r['role'] == 'stop']
    res = {
        'reduced, gate.jsonl e_old, all views (v0+v1)': fits(stop, 'e_old'),
        'reduced, gate.jsonl e_old, v0 only': fits(stop0, 'e_old'),
        'reduced, norm.jsonl e (v0)': fits(nstop, 'e'),
        'normal, norm.jsonl enorm (v0)': fits(nstop, 'enorm'),
    }
    # base macro at step 0 for comparison with log.jsonl 'stop'
    F = collections.defaultdict(list)
    for r in stop: F[r['family']].append(abs(r['e_old']))
    res['base family mean|e_old| (all views)'] = {f: float(np.mean(v)) for f, v in F.items()}
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
