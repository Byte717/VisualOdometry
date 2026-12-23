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
    if f=='DDAD': return int(n.split('/')[1])//80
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
r=lambda v:np.sqrt(np.mean(v**2)); rng=np.random.default_rng(3); T=[]
for f,g in P.items():
    X=np.array([[v[:,:2].mean(1).mean(),v[:,2:4].mean(1).mean()] for v in g])
    A=np.array([[np.abs(v[:,:2].mean(1)).mean(),np.abs(v[:,2:4].mean(1)).mean(),np.abs(v[:,:4].mean(1)).mean()] for v in g]).mean(0)
    S=np.array([np.abs(v[:,:4]).mean(0) for v in g]).mean(0)
    w=[]
    for _ in range(300):
        p=rng.permutation(len(X)); h=len(X)//2; a,b=X[p[:h]],X[p[h:]]; j=int(r(a[:,1])<r(a[:,0])); w.append((r(b.mean(1)),r(b[:,j])))
    w=np.array(w); T.append((*A,*S))
    print('%-10s mean|e| MoGe line %.3f Uni line %.3f two-line average %.3f gain over better %.1f | four models %s | line picked on half the places: gain of average on the other half %.1f'%(f,*A,100*(1-A[2]/min(A[:2])),S.round(3),100*(1-w[:,0].mean()/w[:,1].mean())))
T=np.array(T); print('mean over 7:',T[:7].mean(0).round(3),'over 10:',T.mean(0).round(3))
