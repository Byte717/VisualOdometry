import json, gzip, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
Z = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
M = Z['models']
for s, f in (('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')):
    e = np.array(Z['sets'][s]['e']); p = np.array(Z['sets'][s]['place'])
    rec = [json.loads(l) for l in gzip.open(f'{R}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')]
    for i, m in enumerate(M):
        r = [x for x in rec if x['arm'] == f'{m}/U']
        d = np.array([x['e_med'] for x in r]); sc = [x['scene'] for x in r]
        same = len(d) == e.shape[1] and np.abs(d - e[i]).max() < 1e-5
        print(s, m, len(d), e.shape[1], 'same order', same)
        if same and i == 0:
            mp = {}
            print('   place map consistent', all(mp.setdefault(a, b) == b for a, b in zip(sc, p)), len(set(sc)), len(set(p)))
# FIORD detail
e = np.array(Z['sets']['FIORD']['e']); p = np.array(Z['sets']['FIORD']['place'])
rec = [json.loads(l) for l in gzip.open(f'{R}/experiments/R2/gate1_records/fiord.jsonl.gz', 'rt')]
for i, m in enumerate(M):
    r = [x for x in rec if x['arm'] == f'{m}/U']; d = np.array([x['e_med'] for x in r]); sc = np.array([x['scene'] for x in r])
    print(m, 'multiset same', np.allclose(np.sort(d), np.sort(e[i]), atol=1e-5), 'max diff in order', np.abs(d - e[i]).max())
    # per place sums
    for j in np.unique(p):
        pass
    # match place by value
    idx = [int(np.argmin(np.abs(e[i] - v))) for v in d]
    print('   matched places by value -> consistent mapping:', len({(a, int(p[k])) for a, k in zip(sc, idx)}), 'pairs; ', sorted({(a, int(p[k])) for a, k in zip(sc, idx)}))
