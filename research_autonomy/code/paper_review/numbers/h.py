import json,re,hashlib,collections,numpy as np
D='/private/tmp/claude-501/s/926784174036/scratchpad/pack/devpack/records/'
lk=lambda s:int(hashlib.sha256(('v6split1:eth3d:'+s).encode()).hexdigest(),16)%100>=80
rng=np.random.default_rng(5)
for d in('eth3d','arkv','av2'):
    P=collections.defaultdict(dict); sc={}
    for l in open(D+d+'/labels.jsonl'):
        if d=='eth3d' and lk(re.search(r'"id": ?"([^"/]+)',l).group(1)): continue
        r=json.loads(l); P[r['id']][r['arm']]=abs(r['e_med']); sc[r['id']]=(r['family'],r['scene'])
    arms=sorted({a for v in P.values() for a in v}); print(d,len(P),arms)
    for a,b in(('K ensemble','L1'),('L2','L1'),('L3','L1')):
        if a not in arms or b not in arms: print('no',a,b); continue
        T=collections.defaultdict(lambda:collections.defaultdict(list))
        for i,v in P.items():
            if a in v and b in v: T[sc[i][0]][sc[i][1]].append([v[a],v[b]])
        M=[np.array([np.mean(x,0) for x in F.values()]) for F in T.values()]
        p=np.mean([m.mean(0) for m in M],0); q=np.mean([(rng.multinomial(len(m),np.ones(len(m))/len(m),size=4000)/len(m))@m for m in M],0)
        print('  ',a,'over',b,{f:len(F) for f,F in T.items()},p.round(3),'gain %.1f [%.1f, %.1f]'%(100*(1-p[0]/p[1]),*np.percentile(100*(1-q[:,0]/q[:,1]),[2.5,97.5])))
