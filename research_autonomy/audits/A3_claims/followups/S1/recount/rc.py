import sys, json, re, itertools
sys.dont_write_bytecode=True
import numpy as np
REPO='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
RA=REPO+'/research_autonomy'
sys.path[:0]=[RA+'/code/x22',RA+'/code/x12',REPO+'/reasonedIdeas/other_directions_checks/place_units']
import judge as J, pu_lib as U
D=J.D; SEVEN=D.SEVEN
P,ds,pl,_,bad=D.read_public()
fn=np.load(REPO+'/research_autonomy/results/dimed_errors/errors_44runs.npz')['fn'].astype(str)
assert bad==0 and len(fn)==len(ds)
R=J.load(RA+'/results/x22',ds,fn)
LINES=(('moge2','metricanything_pointmap'),('unidepth_v2','unik3d'))
E={}
for cam,suf in J.KEY.items():
    for m in sum(LINES,()):
        cut=P[m+suf]
        w=np.array([cut[j] if s=='DIODE' else (np.nan if R[m,s,i,'W',cam]['e'] is None else R[m,s,i,'W',cam]['e']) for j,(s,i) in enumerate(zip(ds,fn))],float)
        E[cam,'cut',m]=cut; E[cam,'whole',m]=w
def lines(cam,ph,s,units):
    k=ds==s; u=units[k]; q=np.unique(u)
    return np.array([[np.mean([E[cam,ph,m][k][u==g].mean() for m in L]) for g in q] for L in LINES])
def cpl(a,b):
    a=a-a.mean(-1,keepdims=True); b=b-b.mean(-1,keepdims=True)
    return 2*(a*b).mean(-1)/((a*a).mean(-1)+(b*b).mean(-1))
# real units
real=pl.astype(object).copy()
k=ds=='DDAD'; names=fn[k].tolist()
assert U.sha256(U.SCENE_DRIVES).startswith('9a452c53')
S=U.DdadScenes(names); dg,info=U.drive_groups(json.load(open(U.SCENE_DRIVES)),S.scenes)
lab={n:dg[S.scene(U.ddad_frame(n))] for n in names}; scn={n:S.scene(U.ddad_frame(n)) for n in names}
for a,b in U.DDAD_DUP.items(): lab[a]=lab[b]; scn[a]=scn[b]
real[k]=[lab[n] for n in names]
k2=ds=='DIODE'; real[k2]=[re.search(r'scene_\d+',f).group(0) for f in fn[k2]]
real=real.astype(str)
sc=pl.astype(object).copy(); sc[k]=[scn[n] for n in names]; sc=sc.astype(str)
print('units: DDAD drive',len(set(real[k])),'DDAD scenes',len(set(sc[k])),'DIODE',len(set(real[k2])),'places',{s:len(set(pl[ds==s])) for s in SEVEN})
# gate
txt=open(RA+'/experiments/X22_table5_uncut/shared.out.txt').read()
cam=None; worst=0; n=0; miss=[]
for line in txt.split('\n'):
    if line.startswith('camera unknown:'): cam='U'
    if line.startswith('true camera'): cam='K'
    m=re.match(r'\s+(\S+) \((\d+)\) \|(.*)',line)
    if m:
        cells=m.group(3).split('|'); s=m.group(1)
        for ph,i in (('cut',2),('whole',3)):
            v=cpl(*lines(cam,ph,s,pl)); d=abs(v-float(cells[i].split()[0])); worst=max(worst,d); n+=1
            if not d<=.0051: miss.append((cam,ph,s,v))
print('gate',n,'values, max diff',round(worst,5),'misses',miss)
T={6:2.446911851,5:2.570581836}
def signp(X):
    n=X.shape[-1]; G=np.array(list(itertools.product([1,-1],repeat=n)))
    obs=np.abs(X.sum(-1))
    return (np.abs(X@G.T) >= obs[...,None]-1e-12).mean(-1)
def tint(X):
    n=X.shape[-1]; m=X.mean(-1); h=T[n-1]*X.std(-1,ddof=1)/np.sqrt(n); return m,m-h,m+h
rng=np.random.default_rng(987654321)
for cam in 'UK':
  for ph in ('cut','whole'):
    L=[lines(cam,ph,s,pl) for s in SEVEN]
    x=np.array([cpl(*l) for l in L]); m,lo,hi=tint(x)
    print(f'\n== {cam} {ph}: per set', {s:round(float(v),4) for s,v in zip(SEVEN,x)})
    print(f'pooled {m:.4f} [{lo:.4f},{hi:.4f}] p={signp(x):.6f}')
    loo=[]
    for i,s in enumerate(SEVEN):
        y=np.delete(x,i); a,b,c=tint(y); p=signp(y); loo.append((p,b)); print(f' loo-{s}: mean {a:.4f} lo {b:.4f} p {p:.6f}')
    r=np.array([cpl(*lines(cam,ph,s,real)) for s in SEVEN]); a,b,c=tint(r)
    print(f'real units: DDAD {r[4]:.4f} DIODE {r[5]:.4f} pooled {a:.4f} [{b:.4f},{c:.4f}] p={signp(r):.6f}')
    r2=np.array([cpl(*lines(cam,ph,s,sc)) for s in SEVEN]); a2,b2,c2=tint(r2); print(f'(DDAD 50 scenes, DIODE scans: {a2:.4f} [{b2:.4f},{c2:.4f}])')
    if cam=='K': continue
    # nulls
    N=np.empty((5000,7))
    for i,l in enumerate(L):
        B=rng.permuted(np.tile(l[1],(5000,1)),axis=1); N[:,i]=cpl(np.broadcast_to(l[0],B.shape),B)
    pn=signp(N); mm,ll,_=tint(N)
    n1=(N>0).mean(0); n2=(pn<=.05).mean()
    lo_all=np.all([tint(np.delete(N,i,1))[1]>0 for i in range(7)],0); p_all=np.all([signp(np.delete(N,i,1))<=.05 for i in range(7)],0)
    print('N1',{s:round(float(v),4) for s,v in zip(SEVEN,n1)},'N2',n2,'null P1-P3',((pn<=.05)&(ll>=.15)&lo_all&p_all).mean())
    Q=np.empty((2000,7))
    for i,l in enumerate(L):
        a0=l[0]-l[0].mean(); b0=l[1]-l[1].mean(); sd=np.sqrt(.40/(2-.80)*(a0.var()+b0.var()))
        B=rng.permuted(np.tile(b0,(2000,1)),axis=1); Z=rng.normal(0,sd,B.shape); Q[:,i]=cpl(a0+Z,B+Z)
    mq,lq,_=tint(Q); found=(signp(Q)<=.05)&(lq>0); pc=found.mean()
    print('PC',pc,'also >= .15',((signp(Q)<=.05)&(lq>=.15)).mean(),'mean planted c',Q.mean())
    P1=signp(x)<=.05; P2=lo>=.15; P3=all(p<=.05 and b_>0 for p,b_ in loo); K4=tint(r)[1]>0
    ctl=bool(np.all(np.abs(n1-.5)<=.05) and n2<=.06 and pc>=.80 and not miss)
    print('P1',P1,'P2',P2,'P3',P3,'K4',K4,'controls',ctl,'class','VOID' if not ctl else 'PASS' if (P1 and P2 and P3 and K4) else 'FAIL')
