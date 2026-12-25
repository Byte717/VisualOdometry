# set-level rules on the gate adviser's stored scores (all scenes). share limit; places where nothing passes
from e1 import *
g = np.random.default_rng(5)
NP = dict(road=[71, 9, 8, 7, 5, 2, 2, 2, 2]+[1]*17, foot=[4, 3, 3, 3, 3, 3]+[2]*6+[1]*19); M = dict(road=2, foot=3)
SC = dict(road=[1]*75, foot=[3]*4+[2]*54+[1]*46)      # scored: 75 places of one scene; 166 scenes in 104 groups (this split of 166 is mine)
print({k: (len(v), sum(v)) for k, v in SC.items()})
def prep(kind):
    K, O, n = load(kind); ok = n >= 50; A = O[..., n5].max(-1); y1 = A >= O[..., ring].max(-1); y2 = A >= 1.3*O[..., ring].mean(-1); return ok, y1 & y2, y2
def sets(kind, plan, good, bad, k, D=3000, common=True):
    ok, y, y2 = P[kind]; L = np.array(plan); N = len(L); W = np.argsort(np.argsort(g.random((D, N)), 1), 1) < k; j, b = NM3.index(good), NM3.index(bad); share = np.zeros((D, N)); allno = np.zeros((D, N), bool); q2no = np.zeros((D, N), bool); S_, T = ok.shape[0], ok.shape[1]
    for p, m in enumerate(L):
        c = np.where(W[:, p], b, j); s = g.integers(S_, size=(D, m)); no = np.zeros((D, m)); any1 = np.zeros((D, m), bool); any2 = np.zeros((D, m), bool); ask = np.zeros((D, m))
        for e in range(M[kind]):        # third photo on foot: one of the two drawn again from another scene
            t = np.full((D, m), e) if e < T else g.integers(T, size=(D, m)); s_ = s if e < T else g.integers(S_, size=(D, m)); o = ok[s_, t, c[:, None]]; Y = y[s_, t, c[:, None]] & o; no += o & ~Y; any1 |= Y; any2 |= y2[s_, t, c[:, None]] & o; ask = ask+o
        with np.errstate(all='ignore'): share[:, p] = np.nanmean(np.where(ask > 0, no/np.maximum(ask, 1), np.nan), 1)
        allno[:, p] = ~any1.any(1); q2no[:, p] = ~any2.any(1)
    sh = np.nanmean(share, 1); return sh, allno.sum(1), q2no.sum(1)
P = {k: prep(k) for k in NP}
def show(kind, plan, tag):
    print(f'\n{tag} {kind}: places {len(plan)}'); print(f"{'':24s} share>.10  >.15 | places all no >=1 >=2 >=3 | Q2 none >=1 >=2 | >.10 or Q2 | >.10 or all-no>=2 | mean share")
    for good, bad, k in (('right', 'right', 0), ('small', 'small', 0), ('mid', 'mid', 0), ('small', 'foreign', 1), ('small', 'foreign', 2), ('small', 'foreign', 3), ('small', 'ahead25', 1), ('small', 'ahead25', 2), ('small', 'ahead25', 3), ('small', 'down25', 2), ('small', 'down25', 3), ('small', 'down25', 5), ('small', 'down25', 10)):
        sh, a, q = sets(kind, plan, good, bad, k); f = lambda x: f'{x.mean():.2f}'; print(f'{k:3d} {bad:9s} rest {good:6s}', f(sh > .1), f(sh > .15), '|', f(a >= 1), f(a >= 2), f(a >= 3), '|', f(q >= 1), f(q >= 2), '|', f((sh > .1) | (q >= 1)), '|', f((sh > .1) | (a >= 2)), '|', f'{sh.mean():.3f}')
for k in ('road', 'foot'): show(k, NP[k], 'ruler'); show(k, SC[k], 'scored')
