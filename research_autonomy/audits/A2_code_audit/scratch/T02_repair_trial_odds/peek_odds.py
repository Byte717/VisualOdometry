import gzip, json, numpy as np
Z = json.load(gzip.open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
print([k for k in Z if k != 'sets'], {k: (str(Z[k])[:300]) for k in Z if k != 'sets'})
for s, v in Z['sets'].items():
    e, p = np.array(v['e']), np.array(v['place']); print(s, e.shape, 'places', len(set(p.tolist())), 'photos/place min/max', np.bincount(p)[np.bincount(p) > 0].min(), np.bincount(p).max(), [k for k in v if k not in ('e', 'place')])
