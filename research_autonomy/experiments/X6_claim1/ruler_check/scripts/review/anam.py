import json, numpy as np; g = np.random.default_rng(0); R = [json.loads(l) for l in open('move.jsonl')]
for st, K, N in (('trucks', ('city', 'rural', 'depot'), 26), ('foot', ('market', 'indoor', 'park', 'square'), 31)):
    X = [q for q in R if q[0] in K]
    for c in X[0][3][0]:
        for cam in ((0, 1) if st == 'trucks' else (None,)):
            S = [[o[c] for i, o in enumerate(q[3]) if o[c] is not None and cam in (None, i)] for q in X]; S = np.array([np.mean(v, 0) for v in S if v]); M = np.array([S[g.integers(len(S), size=N)].mean(0) for _ in range(2000)]); q = lambda j: f'{S[:, j].mean():+5.1f} ({M[:, j].std():.1f})'
            print(f"{st} {c:11s} photo {cam} scenes {len(S)} | mean fitted shift, cm, and its chance error for {N} places: side {q(7)} down {q(8)} ahead {q(9)} | turn about the side axis {S[:, 3].mean():+.2f} ({M[:, 3].std():.2f}) deg | time {S[:, 6].mean():+.0f} ms | one scene scatters by {S[:, 7:].std(0).round(1)}")
