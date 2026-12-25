import json, gzip, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
Z = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
for s in ('DDAD', 'iBims-1'):
    e, p = np.array(Z[s]['e']), np.array(Z[s]['place']); X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); n = len(X)
    out = []
    for seed in range(5):
        g = np.random.default_rng(100 + seed); N = 200000; I = g.integers(n, size=(N, n)); A = X[I, 0]; B = X[I, 1]
        cov = ((A - A.mean(1, keepdims=True)) * (B - B.mean(1, keepdims=True))).mean(1); al = np.sqrt(np.maximum(cov, 0)); cl = np.minimum(A.std(1), B.std(1))
        out.append((np.percentile(al, 2.5), np.percentile(al, 97.5), 100*np.mean(al <= cl)))
    print(s, np.round(np.mean(out, 0), 5), np.round(np.std(out, 0), 5))
