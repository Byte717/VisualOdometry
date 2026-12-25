import gzip, json, collections
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
for g in ['zedd','rellis','fiord']:
    c=collections.Counter(); ids=collections.defaultdict(set); none=collections.Counter(); scenes=collections.defaultdict(set)
    for r in map(json.loads, gzip.open(f'{R}/experiments/R2/gate1_records/{g}.jsonl.gz','rt')):
        m,a=r['arm'].rsplit('/',1); c[(m,a)]+=1; ids[(m,a)].add(r['id']); scenes[a].add(r['scene'])
        if r['e_med'] is None: none[(m,a)]+=1
    print(g, sorted(c.items())); print('  none',dict(none)); print('  scenes',{a:len(v) for a,v in scenes.items()})
    print('  keys', list(r.keys()))
