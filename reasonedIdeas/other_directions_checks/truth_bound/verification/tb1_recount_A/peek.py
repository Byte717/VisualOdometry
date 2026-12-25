import gzip, json, numpy as np, sys
R = sys.argv[1]
J = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
print(type(J), list(J.keys()))
for k, v in J.items():
    if k != 'sets': print(k, repr(v)[:800])
for s, d in J['sets'].items():
    print(s, {k: (np.array(v).shape if isinstance(v, list) else repr(v)[:100]) for k, v in d.items()})
Z = np.load(f'{R}/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
print(Z.files)
for k in Z.files:
    a = Z[k]; print(k, a.shape, a.dtype, a[:5] if a.ndim == 1 else a[:2, :5])
