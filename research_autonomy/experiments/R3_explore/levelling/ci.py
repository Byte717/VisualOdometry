"""Scene-bootstrap intervals on dev for the chosen graph and seed-0 controls."""
import json, numpy as np, test, lib
Z = dict(np.load('graph.npz')); n = len(test.rows()); keys, idx, e = test.data('dev'); dev = json.load(open('dev.json'))
a, b = test.links(Z, 'cross', 1.0); out = {}
for name, fn in (('main', None), ('random', test.random_links), ('image', test.image_links)):
    a2, b2 = (a, b) if fn is None else fn(Z, a, b, 0); x, _ = test.solve(Z, a2, b2, n); k = dev['chosen']['k'] if fn is None else dev['controls'][name][0]['k']
    out[name] = dict(k=k, gain=lib.compare(e, test.apply(e, keys, idx, x, k))['macro'])
    if fn is None:
        rng = np.random.default_rng(0)
        for f in sorted({keys[i][0] for i in idx}):
            S = {}
            for i in idx:
                if keys[i][0] == f:
                    S.setdefault(keys[i][1], []).append((e[keys[i]], x[i]))
            S = [np.array(v) for v in S.values()]
            B = [np.corrcoef(np.concatenate([S[j] for j in rng.integers(0, len(S), len(S))]).T)[0, 1] for _ in range(2000)]
            out.setdefault('corr_ci', {})[f] = [float(np.corrcoef(np.concatenate(S).T)[0, 1]), *map(float, np.percentile(B, [2.5, 97.5])), len(S)]
print(json.dumps(out)); json.dump(out, open('dev_ci.json', 'w'), indent=1)
