import gzip, json, collections
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
for g in ('zedd', 'rellis', 'fiord'):
    rows = [json.loads(l) for l in gzip.open(R+g+'.jsonl.gz', 'rt')]
    print(g, len(rows), sorted(rows[0].keys()))
    arms = collections.Counter(r['arm'] for r in rows); print(arms)
    dup = collections.Counter((r['arm'], r['id']) for r in rows); print('dups', sum(v > 1 for v in dup.values()))
    sc = collections.Counter(r['scene'] for r in rows if r['arm'] == 'moge2/U'); print('scenes', len(sc), list(sc.items())[:30])
    print('none e_med', collections.Counter(r['arm'] for r in rows if r['e_med'] is None))
    print('falsy scene', sum(not r['scene'] for r in rows))
