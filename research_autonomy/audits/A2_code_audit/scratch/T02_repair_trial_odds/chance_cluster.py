"""Audit copy (variants: mod "blindT" = trucks makers' truth gate without d, part (b) blind to the height (gate.md:53, JUDGE 3, N452); mod "lens" = foot fault per lens set, 7 sets of 3,7,3,4,3,9,2 ruler groups from m1 output): chance.py's draws, unchanged, collected over many seeds. usage: chance_many.py N seed0 seed1 [mod]
mod: '' (as filed) | 'beta41' (trucks share Beta(4,1) as the comment '3 of 3' implies) | 'unif' (share-unknown row uses Beta(1,1))"""
import numpy as np, sys
from g1 import bounds, L
N = int(sys.argv[1]); s0, s1 = int(sys.argv[2]), int(sys.argv[3]); MOD = sys.argv[4] if len(sys.argv) > 4 else ''; ONLY = sys.argv[5].split(',') if len(sys.argv) > 5 else None
S = np.load('sizes.npy')
ROWS = (('mid', (.012, .021), (.012, .015), None, .5, .8), ('mended', (.018, .021), (.0146, .0155), None, .5, .8), ('old', (.012, .0145), (.0115, .0125), None, .5, .8), ('all', (.012, .021), (.012, .015), None, 1, 1), ('unknown', (.012, .021), (.012, .015), None, 0, 0), ('h5.1', (.012, .021), (.012, .015), 5.1, .5, .8))
res = {r[0]: [] for r in ROWS}
for seed in range(s0, s1):
    g = np.random.default_rng(seed)
    def rest(n, split, R):
        s = np.sqrt(np.array(split))*R; return [s[0]*np.abs(g.normal(1, .5, n))/np.sqrt(1.25)]+[x*g.standard_normal(n) for x in s[1:]]
    def share(p_all, a=2.):
        if g.random() < p_all: return 1.
        return g.beta(a, 1)
    def foot(p_all):
        k = g.integers(4)
        if k == 0: d = g.normal(.027, .015, 31)
        else:
            w = np.array([(1, 1, 1, 1, 1), (3, 3, 3, 1, 0), (.5, .5, .5, 3, 3)][k-1], float); q = S[g.choice(5, 31, p=w/w.sum()), g.integers(0, S.shape[1], 31), 0]; d = -np.nan_to_num(q)
        a = 1. if (MOD == 'unif' and p_all == 0) else 2.
        if MOD == 'lens':
            sh = share(p_all, a); hit = np.repeat(g.random(7) < sh, [3, 7, 3, 4, 3, 9, 2])
        else: hit = g.random(31) < share(p_all, a)
        return d*hit, rest(31, (.64, .36), g.uniform(*RF)), .007
    def trucks(p_all):
        h = g.uniform(3.6, 5.1)/4.4 if HT is None else HT/4.4
        a = 4. if MOD == 'beta41' else (1. if (MOD == 'unif' and p_all == 0) else 2.)
        return g.normal(.0155, .004, 26)*h*(g.random(26) < share(p_all, a)), rest(26, (.49, .33, .18), g.uniform(*RT)), .005
    def gates(x):
        d, r, u = x; n = len(d); hit = d != 0; t = lambda *c: bounds(np.column_stack(c))[0] <= L
        lit = t(*r, d); own = t(*r) if (MOD == 'blindT' and n == 26) else t(r[0], r[1]+d, *r[2:]); un = t(*r, g.normal(0, u, n)*hit); return lit, own, un
    for label, RF, RT, HT, pf, pt in ROWS:
        if ONLY and label not in ONLY: continue
        F, T = np.array([gates(foot(pf)) for _ in range(N)]), np.array([gates(trucks(pt)) for _ in range(N)])
        res[label].append(((F[:, 0] & F[:, 1]).mean(), (T[:, 0] & T[:, 1]).mean()))
for k, v in res.items():
    if not v: continue
    v = np.array(v); p = v[:, 0]*v[:, 1]
    print(f'{k:8s} per-seed BOTH SETS: min {p.min():.4f} max {p.max():.4f} sd {p.std(ddof=1) if len(p)>1 else 0:.4f} | pooled limit bF {v[:,0].mean():.4f} bT {v[:,1].mean():.4f} product {v[:,0].mean()*v[:,1].mean():.4f}', flush=True)
