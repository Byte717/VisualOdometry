import pickle, numpy as np
ER, A = pickle.load(open('lb.pkl', 'rb')); ok = np.isfinite(A[:, 0, 0]); g = np.random.default_rng(41); print(A.shape, ok.sum())
G = dict(right=range(1, 25), right_and_3mm=range(25, 49), sideways_or_ahead_30=(49, 50, 53, 54), up_or_down_30=(51, 52), wrong_sign=(55,))
for name, pool in (('photos 1-120', np.arange(120)), ('photos 121-185, never used for the shift', np.arange(120, 185))):
    pool = pool[ok[pool]]; r = {k: [] for k in G}
    for _ in range(400):
        s = g.choice(pool, 20, replace=False)
        for k, al in G.items():
            a = g.choice(list(al)); S = A[s, a]; m = S.mean(0); r[k].append((np.mean(S[:, 1] > S[:, 0]) >= 2/3, m[1] >= .94*m[3:].max()))
    print(name, len(pool), {k: tuple(np.mean(np.array(v), 0).round(2))+(round(float(np.mean(np.all(v, 1))), 2),) for k, v in r.items()}, '(M2, M3, both)')
