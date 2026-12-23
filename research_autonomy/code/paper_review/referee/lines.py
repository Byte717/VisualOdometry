# reads stored per-photo errors only (public results file; locked ETH3D rows skipped by name before parsing, as the driver's loader does)
import sys,gzip,json,re,numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/driver_x8')
sys.dont_write_bytecode=True
import x8_recount as Q
MO=['moge2','metricanything_pointmap']; UN=['unidepth_v2','unik3d']; FG=['foundationgeo']
R={m:Q.read(m) for m in MO+UN+FG}
k=sorted(set.intersection(*[set(v) for v in R.values()])); print('photos',len(k))
def pl(f,n):
    d=re.findall(r'\d+',n)
    if f=='NYUv2': return int(d[-1])//8
    if f=='DDAD': return int(d[-1])//80
    return Q.place(f,n)
P={f:{} for f in Q.SETS}
for x in k: P[x[0]].setdefault(pl(*x),[]).append([R[m][x] for m in MO+UN+FG])
P={f:[np.array(v) for v in g.values()] for f,g in P.items()}
B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
for z,nm in(('zedd','ZEDD'),('rellis','RELLIS-3D'),('fiord','FIORD')):
    T={}
    for l in gzip.open(B+z+'.jsonl.gz','rt'):
        r=json.loads(l); T.setdefault((r['scene'],r['id']),{})[r['arm']]=r['e_med']
    S={}
    for (s,i),v in T.items(): S.setdefault(s,[]).append([v[m+'/U'] for m in MO+UN+FG])
    P[nm]=[np.array(v) for v in S.values()]
r=lambda v:np.sqrt(np.mean(v**2)); rng=np.random.default_rng(1)
def st(X):
    a,b=X[:,0],X[:,1]; m=(a+b)/2; p=np.sqrt((np.mean(a*a)+np.mean(b*b))/2)
    return 2*np.mean(a*b)/(np.mean(a*a)+np.mean(b*b)),100*(1-r(m)/p),100*(1-r(m)/min(r(a),r(b)))
for f,g in P.items():
    X=np.array([[v[:,:2].mean(1).mean(),v[:,2:4].mean(1).mean()] for v in g]); s=st(X)
    b=np.array([st(X[rng.integers(0,len(X),len(X))]) for _ in range(1500)]); q=np.percentile(b,[2.5,97.5],axis=0)
    a0,b0=X[:,0],X[:,1]; u=lambda x:x.argsort().argsort(); rk=np.corrcoef(u(a0),u(b0))[0,1]; cp=st(X-X.mean(0))[0]
    print('%-10s n%4d rms MoGe line %.3f Uni line %.3f avg %.3f | c %.2f [%.2f,%.2f] c_place %.2f rank %.2f | gain pooled %.1f [%.1f,%.1f] | gain over better line %.1f [%.1f,%.1f]'%(f,len(X),r(a0),r(b0),r((a0+b0)/2),s[0],q[0,0],q[1,0],cp,rk,s[1],q[0,1],q[1,1],s[2],q[0,2],q[1,2]))
# constant for MetricAnything fitted on the seven public sets (photos equal in place, places in set, sets equal), then used on the three later sets
def mac(sets,d,j): return np.mean([np.mean([np.abs(v[:,j]+d).mean() for v in P[f]]) for f in sets])
D=np.arange(-.1,.2,.001); c=D[np.argmin([mac(Q.SETS,d,1) for d in D])]; c0=D[np.argmin([mac(Q.SETS,d,0) for d in D])]
s7=[f for f in Q.SETS if f!='DDAD']; c6=D[np.argmin([mac(s7,d,1) for d in D])]
print('MA best constant on seven sets %.3f, without DDAD %.3f; MoGe-2 best %.3f'%(c,c6,c0))
N=['ZEDD','RELLIS-3D','FIORD']
for d in(0,.0407,c,c6):
    def G(dr):
        A=np.mean([np.mean([np.abs(v[:,1:].mean(1)).mean() for v in dr[f]]) for f in N]); M=np.mean([np.mean([np.abs(v[:,1]+d).mean() for v in dr[f]]) for f in N]); return 100*(1-A/M)
    bs=[G({f:[P[f][i] for i in rng.integers(0,len(P[f]),len(P[f]))] for f in N}) for _ in range(1000)]
    print('fresh sets: average of four over MA + %.3f: %.1f [%.1f, %.1f]'%(d,G(P),*np.percentile(bs,[2.5,97.5])))
