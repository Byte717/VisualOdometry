"""The literal gate on foot, 31 groups, repair perfect, sizes from made-up places (sizes.npy of g2.py: kinds x scenes x [whole, 6 bands]) or from the open walk; with and without the plan's band cut. (a), (b) as bell-shaped rest, larger in single bands."""
import numpy as np, sys
from g1 import bounds, WW, L
S = np.load('sizes.npy'); K = ['small room', 'hall', 'corridor', 'street', 'open square']; N = int(sys.argv[1]); g = np.random.default_rng(int(sys.argv[2]))
MIX = {'places of all five kinds alike': (1, 1, 1, 1, 1), 'mostly indoors': (3, 3, 3, 1, 0), 'mostly outdoors': (.5, .5, .5, 3, 3)}
def groups(w, n=31):
    k = g.choice(5, n, p=np.array(w)/sum(w)); m = 1+(g.random(n) < .45)*g.integers(1, 3, n)       # 50 scenes in 31 groups
    return [S[a, g.integers(0, S.shape[1], b)] for a, b in zip(k, m)]
def total(d, R, fa=1.):
    n = len(d); s = np.sqrt([.64, .36])*R*fa; a = s[0]*np.abs(g.normal(1, .5, n))/np.sqrt(1.25); b = s[1]*g.standard_normal(n); lit = bounds(np.column_stack([a, b, d])); own = bounds(np.column_stack([a, b+d])); return lit, own
for name, w in MIX.items():
    for R in (.012, .015, .018, .021):
        r = []
        for share in (.25, .5, 1):
            c = np.zeros(3)
            for _ in range(N):
                q = np.array([np.sqrt(np.nanmean(x[:, 0]**2))*np.sign(np.nanmean(x[:, 0])) for x in groups(w)]); q[g.random(31) > share] = 0
                l, o = total(q, R); c += [l[0] <= L, o[0] <= L, l[0] <= L and o[0] <= L]
            r.append('/'.join(f'{x:.2f}' for x in c/N))
        print(f'{name:32s} rest {R}: literal / makers\' truth / both, at 25, 50, 100% of groups:', *r, flush=True)
z = [np.sqrt(np.nanmean([np.nanmean(x[:, 0]**2) for x in groups(MIX[m])*1])) for m in MIX for _ in range(200)]; print('rms of the size over 31 groups, per mix:', np.array(z).reshape(3, 200).mean(1).round(4))
