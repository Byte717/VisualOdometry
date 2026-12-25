import sys, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import paper_numbers_2 as Q, paper_numbers as P
pub = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
g = np.random.default_rng(5)
runs = [P.M2, P.UK]
T = Q.table(pub, 'U', runs, Q.SEVEN)
raw, fit, k = Q.own(pub, g, runs, 20)
# brute force for row 0 and draw rows: rebuild weights identically
g = np.random.default_rng(5)
idx = np.concatenate([np.full(sum(map(len, v)), j) for j, v in enumerate(T.values())])
w = np.hstack([np.repeat(np.vstack([np.ones(len(v))/len(v), Q.draw(len(v), g, 20)])/[len(p) for p in v], [len(p) for p in v], 1) for v in T.values()])
X = np.concatenate([np.concatenate(v) for v in T.values()])
for i in range(2):
    E = X[:, i]
    for d in (0, 3, 7):
        tot = 0; ks = []
        for j in range(7):
            o = idx != j
            cand = np.unique(-E[o])
            # objective sum w|e+k| over other sets; evaluate at all candidates (vectorised in chunks)
            ww = w[d, o]; ee = E[o]
            best = None
            # weighted median via sort
            srt = np.argsort(-ee); cs = np.cumsum(ww[srt]); km = -ee[srt][np.searchsorted(cs, cs[-1]/2)]
            # check optimality: objective at km vs at neighbours
            f = lambda kk: (ww*np.abs(ee+kk)).sum()
            grid = km + np.linspace(-.02, .02, 401)
            assert f(km) <= min(f(x) for x in grid) + 1e-12, (i, d, j)
            ks.append(km); m = idx == j
            tot += (w[d, m]*np.abs(E[m]+km)).sum()/7
        print(runs[i], d, 'code', fit[i][d], 'brute', tot, 'k', np.round(ks, 4), 'code k0', np.round(k[i], 4) if d == 0 else '')
    # also raw check
    print('raw0', raw[i][0], np.mean([np.mean([np.abs(p[:, i]).mean() for p in v]) for v in T.values()]))
