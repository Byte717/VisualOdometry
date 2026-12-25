import json, gzip, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
Z = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt')); M = Z['models']
e = np.array(Z['sets']['FIORD']['e']); p = np.array(Z['sets']['FIORD']['place'])
rec = [json.loads(l) for l in gzip.open(f'{R}/experiments/R2/gate1_records/fiord.jsonl.gz', 'rt')]
ids = sorted({x['id'] for x in rec})
D = np.array([[next(x['e_med'] for x in rec if x['arm'] == f'{m}/U' and x['id'] == i) for i in ids] for m in M]); sc = [next(x['scene'] for x in rec if x['id'] == i) for i in ids]
# find the permutation from the first model by exact value, then test all models
perm = [int(np.argmin(np.abs(D[0] - v))) for v in e[0]]
print('perm unique', len(set(perm)) == 92, 'all models agree under it', np.abs(D[:, perm] - e).max())
print('places consistent', len({(sc[k], int(p[n])) for n, k in enumerate(perm)}))
