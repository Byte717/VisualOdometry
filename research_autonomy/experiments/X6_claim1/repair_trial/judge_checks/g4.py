"""As g3, with the plan's band cut: size of the repair per band enters tau_place of the band; bands over .03 or with n < 10 are cut once; the whole is read again on the cells left (at least half of them)."""
import numpy as np, sys, itertools
from scipy.stats import chi2
from g2 import scene, photo, B, KIND
from g1 import L
rng = np.random.default_rng(int(sys.argv[2])); N = int(sys.argv[1]); M = 150
SUB = [tuple(i for i in range(6) if m >> i & 1) for m in range(1, 64)]; AT = {s: i for i, s in enumerate(SUB)}
def reads(z0, z1):
    ok = (z0 >= .5) & (z0 < 30); b = np.where(ok, np.searchsorted(B, z0, 'right')-1, -1); e = np.log(z0/z1); o = np.full(63, np.nan); s = np.zeros(6)
    for i in range(6): s[i] = (b == i).sum()
    for j, S in enumerate(SUB):
        k = np.isin(b, S)
        if k.sum() >= 20: o[j] = np.median(e[k])
    return o, s/max(1, ok.sum())
POOL = {}
for k in KIND:
    X = []
    for _ in range(M):
        s = scene(rng, k); P = [reads(*photo(rng, *s)) for _ in range(3)]; X.append((np.nanmean([p[0] for p in P], 0), np.mean([p[1] for p in P], 0)))
    POOL[k] = X
def bnd(A):
    have = ~np.isnan(A[:, 2]); A = A[have]; n = len(A)
    if n < 3: return n, np.nan, np.nan
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1/n), 1000); W = np.vstack([np.ones(n), W]); q = W@(A*A)/n; m = W@A/n; t = q.sum(1); p = q[:, 0]+(q[:, 1:]-m[:, 1:]**2).sum(1); r = []
    for V, df in ((t, n), (p, n-1)): r.append(np.sqrt(max(V[0]**2/np.quantile(V[1:], .05)*n/(n-1), V[0]*n/chi2.ppf(.05, df))))
    return n, *r
MIX = {'all five kinds alike': (1, 1, 1, 1, 1), 'mostly indoors': (3, 3, 3, 1, 0), 'mostly outdoors': (.5, .5, .5, 3, 3)}
for name, w in MIX.items():
    for R in (.012, .015, .018, .021):
        out = []
        for share in (.5, 1):
            go = nocut = 0; cuts = []
            for _ in range(N):
                ks = rng.choice(5, 31, p=np.array(w)/sum(w)); m = 1+(rng.random(31) < .45)*rng.integers(1, 3, 31); hit = rng.random(31) < share
                Q = []; C = []
                for a, k, h in zip(ks, m, hit):
                    p = [POOL[list(KIND)[a]][rng.integers(M)] for _ in range(k)]; x = np.array([q[0] for q in p]); Q.append(np.where(np.isnan(x).all(0), np.nan, np.sqrt(np.nanmean(x**2, 0)))*h); C.append(np.mean([q[1] for q in p], 0))
                Q, C = np.array(Q), np.array(C); sa, sb = np.sqrt(.64)*R, np.sqrt(.36)*R; ga = np.abs(rng.normal(1, .5, 31))/np.sqrt(1.25); gb = rng.standard_normal(31); mk = lambda j, f=1.: np.column_stack([f*sa*ga, f*sb*gb, Q[:, j]])
                keep = []
                for i in range(6):
                    n, t, p = bnd(mk(AT[(i,)], 1.3))
                    if n >= 10 and p <= .03: keep.append(i)
                nocut += bnd(mk(62))[1] <= L; cuts.append(tuple(i for i in range(6) if i not in keep))
                if keep and C[:, keep].sum(1).mean() >= .5:
                    n, t, p = bnd(mk(AT[tuple(keep)])); go += n >= 20 and t <= L
            top = max(set(cuts), key=cuts.count); out.append(f'{share:.0%} affected: no cut {nocut/N:.2f}, with cut {go/N:.2f} (most often cut: bands {top})')
        print(f'{name:22s} rest {R}:', ' | '.join(out), flush=True)
