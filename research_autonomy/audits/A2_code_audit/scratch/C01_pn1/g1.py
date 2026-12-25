import gzip, json, collections, sys
ROOT='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
for g in ['zedd','rellis','fiord']:
    recs=[json.loads(l) for l in gzip.open(f'{ROOT}/experiments/R2/gate1_records/{g}.jsonl.gz','rt')]
    print(g, len(recs), sorted(recs[0].keys()))
    c=collections.Counter(r['arm'] for r in recs); print(c)
    none=collections.Counter(r['arm'] for r in recs if r['e_med'] is None); print('None', none)
    sc=collections.Counter((r['arm'],) for r in recs)
    print('scenes', len(set(r['scene'] for r in recs)), list(set(r['scene'] for r in recs))[:5], 'ids', len(set(r['id'] for r in recs)))
    print({k: recs[0][k] for k in recs[0] if not isinstance(recs[0][k], (list,dict))})
