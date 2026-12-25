"""L01 check: Table 4 / 5.3 DIODE (true camera: 'on DIODE c_place lies below 0') with DIODE's 6 scenes as the resampling unit instead of its 20 scans."""
import sys
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA + '/code')
import numpy as np
import paper_numbers as P
import paper_numbers_2 as P2
PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
np.seterr(all='ignore')
for arm in 'UK':
    E = {m: P.published(PUB, m+('_withK' if arm == 'K' else '')) for m in (P.M2, P.MA, P.UD, P.UK)}
    K = sorted(k for k in set.intersection(*map(set, E.values())) if k[0] == 'DIODE')
    G = {}
    for k in K: G.setdefault(P.place(*k), []).append([E[m][k] for m in (P.M2, P.MA, P.UD, P.UK)])
    scans = sorted(G); X = np.array([[np.array(G[q])[:, :2].mean(), np.array(G[q])[:, 2:].mean()] for q in scans])
    sc = np.array([q.split('/')[1] for q in scans]); us = sorted(set(sc)); di = np.array([us.index(x) for x in sc])
    v = P.two_lines(X); d = P2.ends(P2.lines(X, P2.draw(len(X), np.random.default_rng(20261223))))
    Wd, p = P2.every(len(us)); Wb = Wd[:, di]/np.bincount(di)[di]; dc = P2.ends(P2.lines(X, Wb), p)
    Xs = np.array([X[di == k].mean(0) for k in range(len(us))]); vs = P.two_lines(Xs); ds_ = P2.ends(P2.lines(Xs, Wd), p)
    print(f'{arm}: {len(scans)} scans, {len(us)} scenes, scans per scene {np.bincount(di).tolist()}')
    for i, n in enumerate(('c', 'c_place')):
        print(f'  {n}: scans {v[i]:+.2f} [{d[0][i]:+.2f}, {d[1][i]:+.2f}] | scenes, cluster exact [{dc[0][i]:+.2f}, {dc[1][i]:+.2f}] | scene means {vs[i]:+.2f} exact [{ds_[0][i]:+.2f}, {ds_[1][i]:+.2f}]')
