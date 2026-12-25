import json,collections,numpy as np
from scipy.stats import spearmanr,rankdata
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X33_signal_audit/out/'
J=lambda f:json.load(open(R+f))
recs=[json.loads(l) for l in open(R+'records.jsonl') if l.strip()]
print('phases',collections.Counter(r['phase'] for r in recs))
print('errors',[(r['phase'],r['arm'],r.get('id')) for r in recs if 'error' in r])
def cost(ph):
    T={};place={};order=[]
    for r in recs:
        if r['phase']!=ph: continue
        k=(r['arm'],r['id']); assert k not in T,('dup',k)
        T[k]=r
        if r['arm']=='full': order.append(r['id']);place[r['id']]=r['place']
    bad=[i for i in order if 'error' in T['full',i]]; order=[i for i in order if i not in bad]
    worst=max(r['K_absrel'] for r in T.values() if 'K_absrel' in r and np.isfinite(r['K_absrel']))
    g=lambda a,i:T[a,i].get('K_absrel',worst) if 'error' in T[a,i] else T[a,i]['K_absrel']
    C=np.array([[g(f'skip{b}',i)-g('full',i) for b in range(24)] for i in order])
    print(ph,'photos',len(order),'full failed',len(bad),'places',len(set(place.values())),'arms',len({a for a,_ in T}),'nonfinite',int((~np.isfinite(C)).sum()))
    return C,order,[place[i] for i in order]
C,ids,pl=cost('cal'); N,nids,_=cost('nyu')
S=J('signals_cal.json')
def al(key,arr):
    idx={v:k for k,v in enumerate(S[key])}; assert set(S[key])==set(ids),(key,'id mismatch')
    return np.array(arr)[[idx[i] for i in ids]]
numel=np.array(S['numel'],float)
g2=al('ids',S['g2']);g2w2=al('ids',S['g2w2']);bi=al('bi_ids',S['bi'])
print('shapes',g2.shape,g2w2.shape,bi.shape,numel,numel.sum())
P={'a':g2@numel/numel.sum(),'b':g2w2.sum(2),'d':bi}
dino=J('dino.json');print('dino ok',dino['ok'])
F={'c':np.array(dino['delta']),'e':np.random.default_rng([20261225,33,5]).random(24),'f':23-np.arange(24.),'planted':np.array(J('planted.json')['planted']['signal'])}
full={k:v.mean(0) for k,v in P.items()};full.update(F)
assert all(np.isfinite(v).all() for v in full.values())
c=C.mean(0)
rho=lambda x,y:spearmanr(x,y).statistic
pt={k:rho(c,full[k]) for k in ['a','b','c','d','e','f','planted']}
print('1 rho',{k:round(v,3) for k,v in pt.items()})
r=rho(C[0::2].mean(0),C[1::2].mean(0));print('2 split r %.3f SB %.3f'%(r,2*r/(1+r)))
print('3 kitti-nyu %.3f'%rho(c,N.mean(0)))
rng=np.random.default_rng(7)
places=sorted(set(pl));pi=np.array([places.index(p) for p in pl]);n=len(places)
keys=list(pt);B={k:[] for k in keys}
for t in range(10000):
    w=np.bincount(rng.integers(0,n,n),minlength=n)[pi].astype(float);w/=w.sum()
    bl=rng.integers(0,24,24)
    y=rankdata((w@C)[bl])
    for k in keys:
        x=(w@P[k]) if k in P else F[k]
        x=rankdata(x[bl])
        with np.errstate(all='ignore'): B[k].append(np.corrcoef(x,y)[0,1])
B={k:np.array(v) for k,v in B.items()}
print('nan redraws',{k:int(np.isnan(v).sum()) for k,v in B.items()})
q=lambda v,l=2.5:[round(float(z),3) for z in np.nanpercentile(v,[l,100-l])]
for k in keys: print('CI',k,q(B[k]),'bonf',q(B[k],0.625))
for k in 'abcd': print('diff',k,'-f',round(pt[k]-pt['f'],3),q(B[k]-B['f']))
prng=np.random.default_rng(11)
for k in 'abcde':
    y=rankdata(c);x=rankdata(full[k])
    obs=np.corrcoef(x,y)[0,1]
    p=(1+sum(np.corrcoef(prng.permutation(x),y)[0,1]>=obs-1e-12 for _ in range(10000)))/10001
    print('perm',k,p)
