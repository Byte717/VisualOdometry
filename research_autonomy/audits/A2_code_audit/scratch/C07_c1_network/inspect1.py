import json, collections, sys
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/r4_C1/runs'
for b in ('b0','b1','b2'):
    rows=[json.loads(x) for x in open(f'{R}/{b}/gate.jsonl')]
    c=collections.Counter((r['family'],r['role'],r['v']) for r in rows)
    keys=collections.Counter((r['family'],r['id'],r['v']) for r in rows)
    dup=[k for k,v in keys.items() if v>1]
    keys0=collections.Counter((r['family'],r['id']) for r in rows if r['v']==0)
    dup0=[k for k,v in keys0.items() if v>1]
    print(b, len(rows), 'dups (fam,id,v):', len(dup), dup[:3], 'dups v0', len(dup0), dup0[:3])
    if b=='b0':
        for k in sorted(c): print(' ',k,c[k])
        S=collections.defaultdict(set); P=collections.defaultdict(set)
        for r in rows:
            S[(r['family'],r['role'],r['v']==0)].add(r['scene']); P[(r['family'],r['role'])].add(r.get('part'))
        for k in sorted(S): print('  sites',k,len(S[k]))
        print(' parts',dict(P))
        # same role for scene across rows?
        roles=collections.defaultdict(set)
        for r in rows: roles[(r['family'],r['scene'])].add(r['role'])
        print(' scenes with >1 role', [k for k,v in roles.items() if len(v)>1][:5])
        # scene shared across families?
        fs=collections.defaultdict(set)
        for r in rows: fs[r['scene']].add(r['family'])
        print(' scene names shared across families', [k for k,v in fs.items() if len(v)>1][:5])
    vs=collections.Counter(r['v'] for r in rows); print(' v counts',dict(vs))
