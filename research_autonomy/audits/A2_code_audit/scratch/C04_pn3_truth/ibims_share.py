import json, gzip, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
Z = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
e, p = np.array(Z['iBims-1']['e']), np.array(Z['iBims-1']['place']); X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); n = len(X)
hit = tot = 0
for seed in range(25):
    g = np.random.default_rng(1000 + seed); N = 200000; I = g.integers(n, size=(N, n)); A = X[I, 0]; B = X[I, 1]
    cov = ((A - A.mean(1, keepdims=True)) * (B - B.mean(1, keepdims=True))).mean(1); al = np.sqrt(np.maximum(cov, 0)); cl = np.minimum(A.std(1), B.std(1))
    hit += int((al <= cl).sum()); tot += N
q = hit / tot; print(f'iBims-1 share {100*q:.3f}% +- {100*np.sqrt(q*(1-q)/tot):.3f} over {tot} draws')
