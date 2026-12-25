import json, collections, hashlib
IDX='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network/ilab_index/'
I=[]
for f in ['ark','av2','ca','hs','ms1','ms2','pi','ta']:
    I+=[json.loads(l) for l in open(IDX+f+'.index.jsonl')]
print('OldIndustrialCity' in {r['scene'] for r in I}, 'SoulCity' in {r['scene'] for r in I})
fam=lambda r: 'MetricScenes' if r['family'].startswith('Metric') else r['family']
drop=lambda r: r['al']>=.25 or abs(r['e'])>=1
def roles(rows):
    S=collections.defaultdict(set); [S[fam(r)].add(r['scene']) for r in rows]; o={}
    for f,s in S.items():
        q=sorted(s,key=lambda x: hashlib.sha256(f'c1:{f}:{x}'.encode()).hexdigest()); a=max(1,round(.10*len(q))); b=max(1,round(.06*len(q)))
        o.update({(f,x):'gate' if i<a else 'stop' if i<a+b else 'train' for i,x in enumerate(q)})
    return o
ro_after=roles([r for r in I if not drop(r)]); ro_before=roles(I)
for name,ro in (('roles after drop',ro_after),('roles before drop (all scenes)',ro_before)):
    print('==',name)
    for f in sorted({fam(r) for r in I}):
        line=[f]
        for rl in (('gate',),('stop',),('gate','stop'),('train',)):
            for vs,vn in (((0,),'v0'),((0,1),'all')):
                q=[r for r in I if fam(r)==f and ro.get((f,r['scene']),'none') in rl and r['v'] in vs]
                line.append('%s/%s %.1f'%('+'.join(rl),vn,100*sum(map(drop,q))/len(q) if q else float('nan')))
        print(' | '.join(line))
