import json, gzip, itertools, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
Z = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
for s in ['iBims-1', 'DDAD', 'HAMMER', 'FIORD', 'ZEDD', 'NYUv2', 'DIODE', 'ETH3D', 'RELLIS-3D', 'KITTI']:
    e, p = np.array(Z[s]['e']), np.array(Z[s]['place'])
    X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); a, b = X.T
    x, y = a - a.mean(), b - b.mean()
    cov = np.mean(x * y); va, vb = x.var(), y.var()
    cp = 2 * cov / (va + vb)
    w = np.sqrt(max(cov, 0)); calm = min(np.sqrt(va), np.sqrt(vb))
    r = min(w, calm); cmax = 2 * r * r / (va + vb)
    # alternate: per-model rather than line means? also photo-weighted
    extra = ''
    n = len(X)
    if n <= 7:
        # exact enumeration over multisets with multinomial weights
        from math import factorial
        tot = 0; hit = 0; vals = []
        for combo in itertools.product(range(n), repeat=n):
            Y = X[list(combo)]; aa, bb = Y.T
            al = np.sqrt(max(np.mean((aa - aa.mean()) * (bb - bb.mean())), 0)); cl = min(aa.std(), bb.std())
            hit += al <= cl; tot += 1; vals.append(al)
        extra = f' exact share give-all {100*hit/tot:.1f}%  exact 2.5/97.5 pct of alone {np.percentile(vals,2.5):.3f} {np.percentile(vals,97.5):.3f}'
    print(f'{s:10s} n={n} c_place={cp:.3f} w={w:.4f} calm={calm:.4f} sdA={np.sqrt(va):.4f} sdB={np.sqrt(vb):.4f} cmax_analytic={cmax:.4f}{extra}')
