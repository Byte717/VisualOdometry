"""Chance that a set stops under the proposed limits, by made-up world. Photos of one place: pairs where the world has pairs (p_*.jsonl), else drawn one by one."""
import json, os, numpy as np
from a1 import load
g = np.random.default_rng(7); L = lambda f: [json.loads(l) for l in open(f)] if os.path.exists(f) else []
RUL = dict(road=[71, 9, 8, 7, 5, 2, 2, 2, 2]+[1]*17, foot=[4, 3, 3, 3, 3, 3]+[2]*6+[1]*19); SCO = dict(road=[1]*75, foot=[3]*4+[2]*54+[1]*46); M = dict(road=2, foot=3); MOST = {('road', 0): 1, ('foot', 0): 1, ('road', 1): 3, ('foot', 1): 5}
def code(y): return 0 if y is None else 1+int(y[1])+int(all(y))          # 0 cannot be asked, 1 no peak, 2 peak but no, 3 yes
def bank(kind, w):
    """cond -> list of photo codes per scene"""
    o = {}
    if w == 'pairs':
        for q in L(f'p_{kind}.jsonl'):
            for c, v in q['o'].items(): o.setdefault(c, []).append([code(x[1]) for x in v])
    elif w == 'geo':
        N = {'right': '0', 'small': 'small', 'down 25': '+d25', 'ahead 25': '+a25', 'side 10': '+s10'}
        for q in L(f'g_{kind}.jsonl'):
            for c, v in q['o'].items():
                if c in N: o.setdefault(N[c], []).append([code(v[1])])
    else:
        for q in [q for x in w.split('+') for q in load(x)]: o.setdefault(q['cond'], []).append([code(q['y'])])
    return o
def stop(kind, B, good, bad, k, scored, D=2000):
    plan = (SCO if scored else RUL)[kind]; N = len(plan); W = np.argsort(np.argsort(g.random((D, N)), 1), 1) < k; share, empty, foreign = np.zeros(D), np.zeros(D), np.zeros(D)
    G, H = (np.array(B[c]) for c in (good, bad))
    for p, m in enumerate(plan):
        X = np.zeros((D, m, M[kind]), int)
        for A, s in ((G, ~W[:, p]), (H, W[:, p])):
            i = g.integers(len(A), size=(D, m)); Y = np.stack([A[i, e] if e < A.shape[1] and A.shape[1] > 1 else A[g.integers(len(A), size=(D, m)), g.integers(A.shape[1], size=(D, m))] for e in range(M[kind])], -1); X[s] = Y[s]
        share += (X != 3).mean((1, 2))/N; empty += (X != 3).all((1, 2)); foreign += (X > 0).any((1, 2)) & (X < 2).all((1, 2))
    a, b, c = share > .1+1e-9, empty > MOST[kind, scored], foreign > 0; return share.mean(), (b if scored else a | b | c).mean(), a.mean(), b.mean(), c.mean()
if __name__ == '__main__':
    for kind, W in (('road', ('truck+jam', 'pairs', 'geo')), ('foot', ('busy+crowd', 'poor', 'pairs', 'geo'))):
        for w in W:
            B = bank(kind, w)
            if '0' not in B: continue
            print(f"\n{kind} {w}: scenes {len(B['0'])}, yes:", {c: f"{np.mean(np.array(B[c]) == 3):.2f}" for c in B if c in ('0', 'small', 'mid', '+d25', '+a25', 'other')})
            for scored in (0, 1):
                for good, bad, k in (('0', '0', 0), ('small', 'small', 0), ('0', '+d25', 1), ('0', '+d25', 2), ('0', '+a25', 2), ('0', 'other', 1), ('0', 'other', 2), ('0', '+d25', 6)):
                    if bad in B and good in B: s = stop(kind, B, good, bad, k, scored); print(f"   {'scored' if scored else 'ruler '} rest {good:5s} {k} places {bad:5s}: mean share {s[0]:.3f} | STOP {s[1]:.2f} | by share {s[2]:.2f}, by places {s[3]:.2f}, by 'fits nowhere' {s[4]:.2f}")
