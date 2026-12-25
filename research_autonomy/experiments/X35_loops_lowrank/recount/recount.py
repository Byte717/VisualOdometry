import json,sys,numpy as np
base=sys.argv[1]
R=[json.loads(l) for l in open(base+'/records.jsonl')]
P=json.load(open(base+'/plan.json'))
T={}
for x in R:
    k=(x['arm'],x['stage']); assert x['id'] not in T.setdefault(k,{}); T[k][x['id']]=x
def boot(ids,place):
    dr=sorted(set(place[i] for i in ids)); n=len(dr)
    g=np.random.default_rng(20261225)
    W=np.array([np.bincount(g.integers(0,n,n),minlength=n) for _ in range(10000)])
    cnt=np.array([sum(place[i]==d for i in ids) for d in dr],float)
    def red(x):
        s=np.array([sum(x[i] for i in ids if place[i]==d) for d in dr])
        return np.mean([x[i] for i in ids]), W@s/(W@cnt)
    return n,red
ci=lambda a:"[%.4f, %.4f]"%tuple(np.percentile(a,[2.5,97.5]))
ids=sorted(T['full','ref']); place={i:T['full','ref'][i]['place'] for i in ids}
for k,v in T.items():
    if k[0]!='CTRL': assert sorted(v)==ids and all(v[i]['place']==place[i] for i in ids),k
n,red=boot(ids,place)
col=lambda a,s,f='K_absrel':{i:T[a,s][i][f] for i in ids}
M={'full':red(col('full','ref'))}
for a in ['L-F','S-F','L-U','L-R0','L-R1','L-R2']: M[a]=red(col(a,'after'))
print('photos',len(ids),'drives',n)
for a,v in M.items(): print(a,'%.4f'%v[0])
k1=M['L-F'][1]-M['S-F'][1]; print('K1 %.4f'%(M['L-F'][0]-M['S-F'][0]),ci(k1),'K1',np.percentile(k1,97.5)>=0)
rm=red({i:np.mean([T[f'L-R{s}','after'][i]['K_absrel'] for s in range(3)]) for i in ids})
k2=M['L-F'][1]-rm[1]; print('K2 %.4f'%(M['L-F'][0]-rm[0]),ci(k2),'K2',np.percentile(k2,97.5)>=0,'rmean %.4f'%rm[0])
p1=1-M['L-F'][1]/M['L-U'][1]; pt=1-M['L-F'][0]/M['L-U'][0]; print('P1 %.4f'%pt,ci(p1),'P1',pt>=0.10 and np.percentile(p1,2.5)>0)
for a in ['full','L-F','S-F']:
    s='ref' if a=='full' else 'after'
    bad=sum(col(a,s,'K_bad').values())/sum(col(a,s,'K_n').values())
    mb=np.mean([T[a,s][i]['K_bad']/T[a,s][i]['K_n'] for i in ids])
    print(a,'bad pooled %.4f perphoto %.4f ratio3x %.4f'%(bad,mb,M[a][0]/M['full'][0]),'wrecked',bool(M[a][0]>=3*M['full'][0] or bad>0.01))
C={s:T['CTRL',s] for s in ['teacher','before','after']}
c=sorted(C['teacher']); assert all(sorted(C[s])==c for s in C)
cp={i:C['teacher'][i]['place'] for i in c}
assert all(C[s][i]['place']==cp[i] for s in C for i in c)
n,red=boot(c,cp)
g=lambda s,f:red({i:C[s][i][f] for i in c})
db,da=g('before','d_ref'),g('after','d_ref')
Am,Ab,Aa=[g(s,'K_absrel') for s in ['teacher','before','after']]
diff=db[1]-da[1]
print('ctrl photos',len(c),'drives',n,'d %.4f %.4f ratio %.4f'%(db[0],da[0],da[0]/db[0]),'diff %.4f'%(db[0]-da[0]),ci(diff))
rec=(Ab[1]-Aa[1])/(Ab[1]-Am[1]); rpt=(Ab[0]-Aa[0])/(Ab[0]-Am[0]); ra=Aa[1]/Am[1]
print('AbsRel M %.4f before %.4f after %.4f'%(Am[0],Ab[0],Aa[0]),'recovery %.4f'%rpt,ci(rec),'after/M %.4f'%(Aa[0]/Am[0]),ci(ra),'neg-denom redraws',int((Ab[1]-Am[1]<=0).sum()))
dist=da[0]<=0.5*db[0] and np.percentile(diff,2.5)>0
err=(rpt>=0.5 and np.percentile(rec,2.5)>0) or (np.percentile(ra,2.5)>=0.9 and np.percentile(ra,97.5)<=1.1)
print('dist',bool(dist),'err',bool(err),'pass',bool(dist and err))
print('Mbad',sum(C['teacher'][i]['K_bad'] for i in c)/sum(C['teacher'][i]['K_n'] for i in c))
print('arms_done',P['arms_done'])
for a,v in P['arms'].items():
    t=v.get('train',{}); print(a,t.get('steps'),t.get('skipped'),t.get('nonfinite'),end='; ')
