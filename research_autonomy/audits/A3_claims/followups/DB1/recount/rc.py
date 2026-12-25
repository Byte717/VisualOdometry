import sys, json, hashlib, numpy as np
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
sys.dont_write_bytecode=True
sys.path += [R+'/research_autonomy/code/x12', R+'/reasonedIdeas/other_directions_checks/place_units']
import e28_without_diode as E28, pu_lib as P
E,ds,blk,pl,lost=E28.read_public()
z=np.load(R+'/research_autonomy/results/dimed_errors/errors_44runs.npz')
ok=np.isfinite(z['E']).all(1); fn=z['fn'].astype(str)[ok]
assert (z['ds'].astype(str)[ok]==ds).all()
allD=z['fn'].astype(str)[z['ds'].astype(str)=='DDAD']
sc=P.DdadScenes(allD)
assert P.sha256(P.SCENE_DRIVES).startswith('9a452c53')
dg,info=P.drive_groups(json.load(open(P.SCENE_DRIVES)),sc.scenes,rule='file')
lab=blk.astype(object)
for i in np.where(ds=='DDAD')[0]:
    lab[i]=dg[sc.scene(P.ddad_frame(P.DDAD_DUP.get(fn[i],fn[i])))]
lab=lab.astype(str)
ng=len(set(lab[ds=='DDAD'])); print('lost',lost,'DDAD groups',ng,'photos',(ds=='DDAD').sum()); assert ng==23
runs=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
base=np.abs(E['moge2']+.0407)
X=np.stack([np.abs(E[r]) for r in runs]+[base],1)
S=E28.SEVEN
def q(a): return np.percentile(a[1:],[2.5,97.5])
def f(a,n=2): lo,hi=q(a); return f'{a[0]:.{n}f} [{lo:.{n}f}, {hi:.{n}f}]'
M=E28.means(X,ds,blk)
m=E28.mean(M,S); print('gate (paper places)',f(100*(1-m[:,0]/m[:,4]),3))
M=E28.means(X,ds,lab)
def rho(M,sets): m=E28.mean(M,sets); return m[:,:-1]/m[:,-1:]
six=[s for s in S if s!='DDAD']
r7=rho(M,S); r6=rho(M,six); d=100*np.log(r7/r6)
for j,r in enumerate(runs): print(r,'lead',f(100*(1-r7[:,j])),'Delta',f(d[:,j]))
D=d[:,0]-d[:,1:].mean(1); lo,hi=q(D); print('D',f(D,3),'width',hi-lo)
adj=100*(1-r7[:,0]*np.exp(-D/100)); print('adj',f(adj,3))
pts=[];k1=True
for j in (1,2,3):
    o=[i for i in (1,2,3) if i!=j]; p=d[:,j]-d[:,o].mean(1); pts.append(p[0]); a,b=q(p); k1&=a<=0<=b; print('placebo',runs[j],f(p,3))
print('range',min(pts),max(pts))
k2=True
dd=ds=='DDAD'
for j in (1,2,3):
    def run(c):
        Y=X[:,[j,4]].copy(); Y[dd,0]*=c; return E28.means(Y,ds,lab)
    def lead(c):
        M2=run(c); m=E28.mean(M2,S); return 100*(1-m[0,0]/m[0,1])
    target=lead(1)+4.5; a,b=0.,1.
    assert lead(0)>target
    for _ in range(50):
        c=(a+b)/2
        if lead(c)>target:a=c
        else:b=c
    M2=run(c)
    dp=100*np.log(rho(M2,S)[:,0]/rho(M2,six)[:,0])
    o=[i for i in (1,2,3) if i!=j]; p=dp-d[:,o].mean(1); k2&=q(p)[1]<0
    print('plant',runs[j],'factor',round(c,4),f(p,3))
k3=hi-lo<=14
print('K1',k1,'K2',k2,'K3',k3)
if hi<0: cls='shown' if not (min(pts)<=D[0]<=max(pts)) else 'below0 within placebo spread'
elif lo>0: cls='other sign'
elif not k2: cls='inconclusive'
elif lo<-4.5: cls='neither'
else: cls='not shown, desk ruled out'
print('class',cls,'| adj lo>0',q(adj)[0]>0)
