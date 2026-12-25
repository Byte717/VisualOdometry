"""The chance that a run comes about if the repair is perfect. Everything unknown is drawn: share of places with the fault, kind of places on foot, height on trucks, rest."""
import numpy as np, sys
from g1 import bounds, L
g = np.random.default_rng(int(sys.argv[1])); N = int(sys.argv[2]); S = np.load('sizes.npy')
def rest(n, split, R):
    s = np.sqrt(np.array(split))*R; return [s[0]*np.abs(g.normal(1, .5, n))/np.sqrt(1.25)]+[x*g.standard_normal(n) for x in s[1:]]
def share(p_all): return 1. if g.random() < p_all else g.beta(2, 1)          # one open walk of one had it; three open truck scenes of three
def foot(p_all):
    k = g.integers(4)
    if k == 0: d = g.normal(.027, .015, 31)
    else:
        w = np.array([(1, 1, 1, 1, 1), (3, 3, 3, 1, 0), (.5, .5, .5, 3, 3)][k-1], float); q = S[g.choice(5, 31, p=w/w.sum()), g.integers(0, S.shape[1], 31), 0]; d = -np.nan_to_num(q)
    return d*(g.random(31) < share(p_all)), rest(31, (.64, .36), g.uniform(*RF)), .007
def trucks(p_all):
    h = g.uniform(3.6, 5.1)/4.4 if HT is None else HT/4.4; return g.normal(.0155, .004, 26)*h*(g.random(26) < share(p_all)), rest(26, (.49, .33, .18), g.uniform(*RT)), .005
def gates(x):
    d, r, u = x; n = len(d); hit = d != 0; t = lambda *c: bounds(np.column_stack(c))[0] <= L
    lit = t(*r, d); own = t(r[0], r[1]+d, *r[2:]); un = t(*r, g.normal(0, u, n)*hit); return lit, own, un
for label, RF, RT, HT, pf, pt in (('rest between the two readings of (b)', (.012, .021), (.012, .015), None, .5, .8), ('rest by the mended reading of (b)', (.018, .021), (.0146, .0155), None, .5, .8), ('rest by the old reading of (b)', (.012, .0145), (.0115, .0125), None, .5, .8), ('as row 1, fault common to all places', (.012, .021), (.012, .015), None, 1, 1), ('as row 1, share quite unknown', (.012, .021), (.012, .015), None, 0, 0), ('as row 1, height as paint reads it, 5.1 cm', (.012, .021), (.012, .015), 5.1, .5, .8)):
    F, T = np.array([gates(foot(pf)) for _ in range(N)]), np.array([gates(trucks(pt)) for _ in range(N)]); f, t = F.mean(0), T.mean(0); b = lambda X: (X[:, 0] & X[:, 1]).mean()
    print(f'{label:46s} foot: words {f[0]:.2f}, makers own {f[1]:.2f}, both {b(F):.2f}, uncertainty only {f[2]:.2f} | trucks {t[0]:.2f} {t[1]:.2f} {b(T):.2f} {t[2]:.2f} | BOTH SETS: words and makers {b(F)*b(T):.3f}, words, .025 of repaired truth only {f[0]*t[0]:.3f}, uncertainty and makers {(F[:,1]&F[:,2]).mean()*(T[:,1]&T[:,2]).mean():.3f}, uncertainty, repaired only {f[2]*t[2]:.2f}', flush=True)
