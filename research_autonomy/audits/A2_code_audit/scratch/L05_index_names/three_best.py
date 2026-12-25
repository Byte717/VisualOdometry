import gzip, json, collections, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
for arm in 'UK':
    M = collections.defaultdict(list)
    for s in ('zedd', 'rellis', 'fiord'):
        d = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in map(json.loads, gzip.open(R+s+'.jsonl.gz', 'rt')):
            m, a = r['arm'].rsplit('/', 1)
            if a == arm and r['e_med'] is not None: d[m][r['scene']].append(abs(r['e_med']))
        for m, v in d.items(): M[m].append(np.mean([np.mean(x) for x in v.values()]))
    print(arm, {m: round(float(np.mean(v)), 4) for m, v in M.items() if len(v) == 3})
