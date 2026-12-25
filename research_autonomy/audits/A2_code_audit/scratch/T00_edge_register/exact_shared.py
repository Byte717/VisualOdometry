"""T00: exact bootstrap (all draws of places) of the X22 'whole minus cut' changes of c and c_place on HAMMER (7 places, 7^7 ordered draws)
and ETH3D (10 places, all 92,378 multisets with multinomial weights). Same tables as code/x22/shared_after.py. Writes nothing."""
import itertools, os, sys
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')); sys.path.insert(0, RA+'/code/x22')
from math import factorial, lgamma
import judge as J
import shared as S
D = J.D
def comps(n, k):
    if k == 1: yield (n,); return
    for i in range(n+1):
        for r in comps(n-i, k-1): yield (i,)+r
def wshare(t, C):
    """t: places x 2, C: draws x places counts -> c, c_place (weighted by counts)."""
    w = C/C.sum(1, keepdims=True); a, b = t[:, 0], t[:, 1]
    ab, aa, bb, ma, mb = w@(a*b), w@(a*a), w@(b*b), w@a, w@b
    return 2*ab/(aa+bb), 2*(ab-ma*mb)/(aa-ma**2+bb-mb**2)
def wq(x, p, q):
    o = np.argsort(x); c = np.cumsum(p[o]); return x[o][np.searchsorted(c, q*c[-1])]
def main(argc, *argv):
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(RA+'/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist())); np.seterr(all='ignore')
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    table = lambda s, c: [np.array([[np.mean([z[m, c][(ds == s) & (pl == g)].mean() for m in L]) for L in S.LINES] for g in np.unique(pl[ds == s])]) for z in (was, new)]
    for s in ('HAMMER', 'ETH3D'):
        n = len(np.unique(pl[ds == s])); C = np.array(list(comps(n, n)), float); lw = np.array([lgamma(n+1)-sum(lgamma(k+1) for k in r) for r in C]); p = np.exp(lw - n*np.log(n)); print(f'{s}: {n} places, {len(C)} multisets, mass {p.sum():.6f}')
        for c in 'UK':
            T = table(s, c); a, b = (wshare(t, C) for t in T); a0, b0 = (wshare(t, np.ones((1, n))) for t in T)
            for nm, i in (('c', 0), ('c_place', 1)):
                d = b[i]-a[i]; ok = np.isfinite(d); d0 = (b0[i]-a0[i])[0]
                print(f'  {c} {nm} whole-cut: {d0:+.3f} [{wq(d[ok], p[ok], .025):+.3f}, {wq(d[ok], p[ok], .975):+.3f}]  mass<=0 {p[ok][d[ok] <= 0].sum()/p[ok].sum()*100:.2f}%  mass>=0 {p[ok][d[ok] >= 0].sum()/p[ok].sum()*100:.2f}%  nonfinite mass {p[~ok].sum()*100:.3f}%')
    return 0
if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
