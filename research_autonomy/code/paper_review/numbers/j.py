from lib import *
import json,re,hashlib,collections
D='/private/tmp/claude-501/s/926784174036/scratchpad/results/blockD/'
lk=lambda s:int(hashlib.sha256(('v6split1:eth3d:'+s).encode()).hexdigest(),16)%100>=80
P={}
for sd in('s0','s1','s2'):
    for s in S:
        for l in open(D+sd+'/'+s+'.jsonl'):
            i=re.search(r'"id": ?"([^"]+)"',l).group(1)
            if s=='ETH3D' and lk(i.split('/')[0]): continue
            r=json.loads(l); P.setdefault((s,i),[abs(r['e_old']),[],r['scene']])[1].append(r['e_new'])
rng=np.random.default_rng(3)
for nm,key in(('scene field',lambda s,i,sc:sc),('photos',lambda s,i,sc:i),('c1',lambda s,i,sc:pl(s,i,'c1'))):
    T={}
    for s in S:
        H=collections.defaultdict(list)
        for (f,i),(o,n,sc) in P.items():
            if f==s: H[key(s,i,sc)].append([o,np.mean(np.abs(n)),abs(np.mean(n))])
        T[s]=np.array([np.mean(v,0) for v in H.values()])
    p=np.mean([t.mean(0) for t in T.values()],0); q=np.mean([(rng.multinomial(len(t),np.ones(len(t))/len(t),size=4000)/len(t))@t for t in T.values()],0)
    print(nm,{s:len(t) for s,t in T.items()},p.round(3),'mean|e| %.1f'%g(p[1],p[0]),ci(g(q[:,1],q[:,0])).round(1),'|mean e| %.1f'%g(p[2],p[0]),ci(g(q[:,2],q[:,0])).round(1))
