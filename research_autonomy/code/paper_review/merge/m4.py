# (1) MetricAnything and best lines in Table 3's own counting; (2) 5.1 intervals with NYUv2 and DDAD pooled; (3) KITTI etc
import numpy as np
from m1 import *
A8=['moge2','moge3','foundationgeo','metricanything_pointmap','depth_pro','depthpro2','unidepth_v2','unik3d','depthpro2_h']
R={m:rd(m) for m in A8}; ks=sorted(R['moge2']); s=np.array([k[0] for k in ks]); E={m:np.array([R[m].get(k,np.nan) for k in ks]) for m in A8}
def grp(pool):
    G={f:{} for f in S7}
    for i,k in enumerate(ks):
        f,n=k; G[f].setdefault(pl(f,n) if pool or f not in('NYUv2','DDAD') else n,[]).append(i)
    return {f:[np.array(v) for v in g.values()] for f,g in G.items()}
G0,G1=grp(False),grp(True)
pe=lambda e,G:np.mean([np.mean([np.abs(e[i]).mean() for i in g]) for g in G.values()])
for m in A8: print('Table-3 counting |e|',m,round(pe(E[m],G0),4))
L=[np.mean([E[m] for m in l],0) for l in(['moge2','moge3','metricanything_pointmap'],['foundationgeo'],['unidepth_v2','unik3d'],['depth_pro','depthpro2'])]
print('lines',[round(pe(l,G0),4) for l in L],'mean',round(np.mean([pe(l,G0) for l in L]),4),'all four',round(pe(np.mean(L,0),G0),4))
e5=np.mean([E[m] for m in('moge2','foundationgeo','depthpro2','unidepth_v2','unik3d')],0); ma,h=E['metricanything_pointmap'],E['depthpro2_h']
ref=np.where(s=='DDAD',E['foundationgeo'],ma); rng=np.random.default_rng(3)
for nm,G in(('photo=place',G0),('pooled',G1)):
    P={f:[(len(i),np.abs(e5[i]).sum(),np.abs(ref[i]).sum(),np.abs(ma[i]).sum(),np.abs(h[i]).sum(),np.abs(E['moge2'][i]).sum()) for i in g] for f,g in G.items()}
    P={f:np.array(v) for f,v in P.items()}
    def g(P): 
        M=np.mean([v[:,1:].sum(0)/v[:,0].sum() for v in P.values()],0); return 100*(1-M[0]/M[1:])
    b=[g({f:v[rng.integers(0,len(v),len(v))] for f,v in P.items()}) for _ in range(3000)]; lo,hi=np.percentile(b,[2.5,97.5],axis=0)
    print(nm,[('%.1f [%.1f, %.1f]'%z) for z in zip(g(P),lo,hi)])
