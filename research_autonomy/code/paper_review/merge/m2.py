import numpy as np, sys
from m1 import *
rng=np.random.default_rng(5)
GU,GK=gate('/U'),gate('/K')
ix={m:i for i,m in enumerate(M[:5]+['ensemble'])}
def sites(P,cols,add=()):
    # per place mean |e + add|
    ad=np.zeros(len(cols)); 
    for j,a in add: ad[j]=a
    return {f:np.array([np.abs(v[:,cols]+ad).mean(0) for v in g]) for f,g in P.items()}
def gain(T,n=4000,sets=None):
    sets=sets or list(T); g=lambda M:100*(1-np.mean([m[0] for m in M])/np.mean([m[1] for m in M]))
    b=[g([T[f][rng.integers(0,len(T[f]),len(T[f]))].mean(0) for f in sets]) for _ in range(n)]
    return '%.1f [%.1f, %.1f]'%(g([T[f].mean(0) for f in sets]),*np.percentile(b,[2.5,97.5]))
E=ix['ensemble'];A=ix['metricanything_pointmap'];MO=ix['moge2'];UK=ix['unik3d'];UD=ix['unidepth_v2'];FG=ix['foundationgeo']
print('Table1 avg/MA',gain(sites(GU,[E,A])),' no RELLIS',gain(sites(GU,[E,A]),sets=['ZEDD','FIORD']),' avg/UniK3D',gain(sites(GU,[E,UK])))
for d in(.028,.0407): print('avg / MA+%.4f'%d,gain(sites(GU,[E,A],[(1,d)])))
print('camera avg/MA',gain(sites(GK,[E,A])),'avg/UniK3D',gain(sites(GK,[E,UK])),'avg/UniDepth',gain(sites(GK,[E,UD])),'no RELLIS',gain(sites(GK,[E,UD]),sets=['ZEDD','FIORD']),'avg/FG',gain(sites(GK,[E,FG])))
for s in(None,['ZEDD','FIORD']): print(s,'K over MoGe-2: UniK3D',gain(sites(GK,[UK,MO]),sets=s),'UniDepth',gain(sites(GK,[UD,MO]),sets=s))
# seven sets, constants
U=build('')
print('MA own const best on seven (mean |e| over sets):')
best=min((np.mean([np.mean([np.abs(v[:,A]+d).mean() for v in g]) for g in U.values()]),d) for d in np.arange(-.05,.15,.002)); print(best)
# five models of 3.2 vs DISTINCT, photos equal
E7={f:np.concatenate(g) for f,g in U.items()}
def g5(cols,ref):
    a=np.mean([np.abs(v[:,cols].mean(1)).mean() for v in E7.values()]); 
    b=np.mean([np.abs(v[:,ref]).mean() for v in E7.values()]); return a,b,100*(1-a/b)
sec32=[MO,A,UD,UK,FG]; dis=[MO,FG,5,UD,UK]
for nm,cl in(('sec3.2',sec32),('distinct',dis)):
    print(nm,[np.round(g5(cl,r),3) for r in(MO,A,6)])
# constant with sets redrawn, places redrawn too
T={f:np.array([[np.abs(v[:,MO]+.0407436).mean(),np.abs(v[:,MO]).mean()] for v in g]) for f,g in U.items()}
print('constant published run',gain(T)); 
b=[];F=list(T)
for _ in range(6000):
    s=rng.integers(0,7,7); m=np.array([T[F[i]][rng.integers(0,len(T[F[i]]),len(T[F[i]]))].mean(0) for i in s]); b.append(100*(1-m[:,0].mean()/m[:,1].mean()))
print('sets redrawn too',np.percentile(b,[2.5,97.5]).round(1))
m=np.array([t.mean(0) for t in T.values()]); b=[(lambda q:100*(1-q[:,0].mean()/q[:,1].mean()))(m[rng.integers(0,7,7)]) for _ in range(6000)]; print('sets only',np.percentile(b,[2.5,97.5]).round(1))
