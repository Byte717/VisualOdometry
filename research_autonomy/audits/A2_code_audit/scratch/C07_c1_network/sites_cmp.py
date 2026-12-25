import json, sys, collections, re, hashlib
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code')
import c1_score as c, paper_numbers as pn
R=RA+'/results/r4_C1/runs'
for s in c.SETS+c.FRESH:
    rows=[json.loads(x) for x in open(f'{R}/b0/panel/{s}.jsonl')]
    v=collections.Counter(r['v'] for r in rows)
    ids=[r['id'] for r in rows]
    a=[c.site(s,r) for r in rows]
    if s in c.SETS:
        b=[str(pn.place(s,r['id'])) for r in rows]
        mism=sum(str(x)!=str(y) for x,y in zip(a,b))
        # partition equality
        pa=collections.defaultdict(set); pb=collections.defaultdict(set)
        for i,x,y in zip(ids,a,b): pa[x].add(i); pb[y].add(i)
        same=sorted(map(frozenset,pa.values()))==sorted(map(frozenset,pb.values()))
    else:
        mism=None; same=None
    sc=collections.Counter(r['scene'] for r in rows)
    print(s, 'rows',len(rows),'v',dict(v),'unique ids',len(set(ids)),'c1 sites',len(set(a)),'scene field values',len(sc),'partition same as paper_numbers.place:',same, 'examples', ids[:2], [r['scene'] for r in rows[:2]])
    if s=='ETH3D':
        print('  ETH3D scenes', sorted(sc))
        keep=[x for x in sc if int(hashlib.sha256(f'v6split1:eth3d:{x}'.encode()).hexdigest(),16)%100<80]
        print('  kept by paper_numbers hash', sorted(keep))
    if s=='DIODE':
        print('  DIODE scenes', sorted(sc), 'site counts', collections.Counter(a).most_common(25))
    if s=='DDAD':
        cnt=collections.Counter(a); print('  DDAD photos per site min/max', min(cnt.values()), max(cnt.values()))
