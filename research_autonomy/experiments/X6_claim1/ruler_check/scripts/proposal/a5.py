"""For information only, after everything was fixed: chance of a stop by share alone at limits 10, 15, 25%, new and old far set; ruler scenes."""
import a4, json, os, numpy as np
from a1 import load
def bank(kind, w, old):
    o = {}; j = 2 if old else 1
    if w == 'pairs':
        for q in a4.L(f'p_{kind}.jsonl'):
            for c, v in q['o'].items(): o.setdefault(c, []).append([a4.code(x[j]) for x in v])
    else:
        for q in [q for x in w.split('+') for q in load(x)]: o.setdefault(q['cond'], []).append([a4.code(q['y_old' if old else 'y'])])
    return o
def shares(kind, B, good, bad, k, D=2000):
    g = np.random.default_rng(5); plan = a4.RUL[kind]; N = len(plan); W = np.argsort(np.argsort(g.random((D, N)), 1), 1) < k; s = np.zeros(D); G, H = np.array(B[good]), np.array(B[bad]); M = a4.M[kind]
    for p, m in enumerate(plan):
        X = np.zeros((D, m, M))
        for A, z in ((G, ~W[:, p]), (H, W[:, p])):
            i = g.integers(len(A), size=(D, m)); Y = np.stack([A[i, e] if A.shape[1] > e and A.shape[1] > 1 else A[g.integers(len(A), size=(D, m)), g.integers(A.shape[1], size=(D, m))] for e in range(M)], -1); X[z] = Y[z] != 3
        s += X.mean((1, 2))/N
    return s
for kind, W in (('road', ('truck+jam', 'pairs', 'geo')), ('foot', ('busy+crowd', 'poor', 'pairs', 'geo'))):
    for w in W:
        for old in (0, 1):
            if w == 'geo' and old: continue
            B = a4.bank(kind, w) if w == 'geo' else bank(kind, w, old)
            if '0' not in B: continue
            print(kind, f'{w:11s}', 'old far' if old else 'new far', f"photos {np.array(B['0']).size}", {c: round(float((np.array(B[c]) == 3).mean()), 2) for c in ('0', 'small', 'mid', '+d25', '+a25') if c in B}, '| STOP at 10/15/25%:', ' ; '.join(f"{n} "+'/'.join(f'{(s > l+1e-9).mean():.2f}' for l in (.1, .15, .25)) for n, s in ((n, shares(kind, B, *a)) for n, a in (('right', ('0', '0', 0)), ('small', ('small', 'small', 0)), ('mid', ('mid', 'mid', 0)), ('4 places 25 down', ('0', '+d25', 4))) if a[1] in B)))
