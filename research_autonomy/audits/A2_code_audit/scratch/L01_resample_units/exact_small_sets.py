"""L01 check: single-set gains on the sets with <= 10 places, printed from random draws (e28 own10 for 5.5 'seven with an interval that excludes 0'; x22 judge.py set by set), against exact intervals (all multisets, multinomial chances), as Table 4 does for these sets."""
import sys, gzip, json, collections
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path[:0] = [RA + '/code/x22', RA + '/code/x12', RA + '/code']
import numpy as np
import judge as J
import paper_numbers_2 as P2
D = J.D; np.seterr(all='ignore')
P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(RA + '/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
f = lambda D_, a, b: 100*(1-D_[..., a]/D_[..., b])
def exact(e_new, e_old, s):
    q = np.unique(pl[ds == s]); A = np.array([[np.abs(e_new[(ds == s) & (pl == g)]).mean(), np.abs(e_old[(ds == s) & (pl == g)]).mean()] for g in q]); W, p = P2.every(len(q)); return f(A.mean(0), 0, 1), *P2.ends(f(W@A, 0, 1), p).ravel()
for s in ('ETH3D', 'HAMMER'):
    for z, w in ((was, 'cut'), (new, 'whole')):
        for c in 'UK':
            e = z['moge2', c]; print(f'{s} {w} {c}: constant over MoGe-2 exact {D.t(exact(e+D.CONST, e, s))}')
# FIORD, true camera, cut (e28 own10)
for i, (s, G) in enumerate(D.read_three('K').items()):
    a = np.array([[np.abs(p[D.M2]+D.CONST).mean(), np.abs(p[D.M2]).mean()] for p in G]); W, p = P2.every(len(a)) if len(a) <= 10 else (None, None)
    if W is not None: print(f'{s} K (cut), {len(a)} places: constant over MoGe-2 exact {D.t((f(a.mean(0), 0, 1), *P2.ends(f(W@a, 0, 1), p).ravel()))}')
