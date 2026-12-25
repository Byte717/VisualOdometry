import json,numpy as np,collections as C
import os; X=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')   # path made relative when copied into the repo
S=['NYUv2','ETH3D','iBims-1','DDAD','HAMMER','DIODE']
R={};skip=0;dup=C.Counter()
for l in open(X+'/results/main1/records.jsonl'):
    try: r=json.loads(l)
    except Exception: skip+=1;continue
    k=(r['arm'],r['set'],str(r['id'])); dup[k]+=k in R; R[k]=r
print('skipped',skip,'dups',sum(dup.values()),'arms',C.Counter(k[0] for k in R))
full={(s,i) for a,s,i in R if a=='full'}; wf={(s,i) for a,s,i in R if a=='W-F'}
both=full&wf; keys=sorted(k for k in both if R[('full',)+k]['K_n']!=0)
print('both',len(both),'excl K_n0',len(both)-len(keys))
T=json.load(open(X+'/sample_b.json'))['test']
for s in S:
    t={str(p['id']) for p in T[s]}; n=sum((s,i) in both for i in t)
    print(s,'used',sum(k[0]==s for k in keys),'present',n,'of',len(t),n*2>=len(t),'extra',sum(k[0]==s and k[1] not in t for k in keys))
def pm(a,s,ks):
    d=C.defaultdict(list)
    for k in ks:
        if k[0]==s:
            r=R[(a,)+k]; assert np.isfinite(r['K_absrel']),(a,k); d[str(R[('full',)+k]['place'])].append(r['K_absrel'])
    return np.array([np.mean(d[p]) for p in sorted(d)])
F={s:pm('full',s,keys) for s in S};W={s:pm('W-F',s,keys) for s in S}
print('places',[len(F[s]) for s in S])
rs=[W[s].mean()/F[s].mean() for s in S];r=np.mean(rs)
print('r_s',' '.join(f'{s}={v:.4f}' for s,v in zip(S,rs)),'r',f'{r:.5f}')
g=np.random.default_rng(20261226);B=np.empty(10000)
for b in range(10000):
    v=[]
    for s in S:
        n=len(F[s]);c=np.bincount(g.integers(0,n,n),minlength=n)
        v.append((c@W[s])/(c@F[s]))
    B[b]=np.mean(v)
lo,hi=np.percentile(B,[2.5,97.5]);print('CI',f'{lo:.5f} {hi:.5f}')
print('mark','LITTLE LOSS' if r<=1.05 and hi<=1.10 and max(rs)<=1.2 else 'KILL' if lo>1.10 else 'NOT SHOWN')
vk=[k for k in keys if ('ViT-B',)+k in R]
print('ViT-B n',len(vk),'of',len(keys),'mean ratios',np.mean([pm('ViT-B',s,vk).mean()/pm('full',s,vk).mean() for s in S]))
print('ratio set-equal means',np.mean([W[s].mean() for s in S])/np.mean([F[s].mean() for s in S]))
