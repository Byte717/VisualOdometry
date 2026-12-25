"""Judge's own gate arithmetic, written from the words of PROTOCOL.md section 5 (nothing imported from gate.py or x6_tau.py)."""
import numpy as np
from scipy.stats import chi2
L = .025
def redraw(n, seed=0):
    g = np.random.default_rng(seed); return g.multinomial(n, np.full(n, 1/n), 2000)
WW = {n: redraw(n) for n in (26, 31, 20, 23)}
def bounds(A):
    """A: places x parts, first = (a). returns tau_total, tau_place"""
    n = len(A); W = WW[n]; q = lambda w: (w@(A*A)/n); m = lambda w: (w@A/n)
    one = np.ones(n); tot = lambda w: np.sqrt(q(w).sum(-1)); 
    def pl(w): x = q(w)-m(w)**2; x[..., 0] = q(w)[..., 0]; return np.sqrt(x.sum(-1))
    out = []
    for f, df in ((tot, n), (pl, n-1)):
        v = float(f(one)); qq = np.quantile(f(W), .05); out.append(max(v*v/qq*n/(n-1), v*np.sqrt(n/chi2.ppf(.05, df))))
    return out
if __name__ == '__main__':
    import sys
    N = int(sys.argv[1]); seed = int(sys.argv[2]); g = np.random.default_rng(seed)
    for kind, n, split, size in (('foot', 31, (.64, .36), (.027, .015)), ('trucks', 26, (.49, .33, .18), (.0155, .004))):
        for R in (.012, .015, .021):
            row = []
            for share in (0, .1, .25, .5, .75, 1):
                full = own = joint = 0
                for _ in range(N):
                    s = np.sqrt(np.array(split))*R; a = s[0]*np.abs(g.normal(1, .5, n))/np.sqrt(1.25); rest = [s[i]*g.standard_normal(n) for i in range(1, len(split))]
                    hit = np.zeros(n); hit[g.permutation(n)[:round(share*n)]] = 1; d = hit*g.normal(*size, n)
                    f = bounds(np.column_stack([a, *rest, d]))[0] <= L; o = bounds(np.column_stack([a, rest[0]+d, *rest[1:]]))[0] <= L; full += f; own += o; joint += f and o
                row.append(f'{full/N:.2f}/{own/N:.2f}/{joint/N:.2f}')
            print(kind, R, 'shares 0 .1 .25 .5 .75 1: literal / makers own / both:', *row, flush=True)
