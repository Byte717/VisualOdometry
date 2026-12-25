import gzip, json, numpy as np, collections
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
for s in ['zedd','rellis','fiord']:
    recs=[json.loads(l) for l in gzip.open(RA+f'/experiments/R2/gate1_records/{s}.jsonl.gz','rt')]
    print('==',s,len(recs), 'keys', list(recs[0].keys()))
    print(' ex', {k:recs[0][k] for k in recs[0] if k!='e_med'})
    arms=collections.Counter(r['arm'] for r in recs); print(' arms', dict(arms))
    c=collections.Counter((r['id'],r['arm']) for r in recs); print(' dup (id,arm):', sum(v>1 for v in c.values()))
    ids=list(dict.fromkeys(r['id'] for r in recs)); print(' ids', len(ids), ids[:6])
    if 'scene' in recs[0]:
        sc=collections.Counter(r['scene'] for r in recs if r['arm']=='moge2/U'); print(' scenes', len(sc), list(sc.items())[:50])
