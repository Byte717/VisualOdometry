"""Truck ruler: which scenes, which weights, which bound? Made-up errors on the real layout (places, areas, speeds, months) of the 125 + 40 candidates and the 78 scored places.
One error per scene (the hard case: one part of section 5 dominates). True value = root mean square of the same made-up error over the 78 scored key frames of that world."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import json, sys, numpy as np
from scipy.stats import chi2, t as tdist
W='/private/tmp/claude-501/s/926784174036/scratchpad/ruler_sim/'
rows=json.load(open(W+'rows.json')); R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/groups/truck_ruler_scenes.json'
info={r['scene']:r for r in json.load(open(R))}
A=[r for r in rows if r['cand'] and r['area']!='highway']; H=sorted([r for r in rows if r['cand'] and r['area']=='highway'],key=lambda r:r['scene']); S=[r for r in rows if not r['cand'] and r['area']!='highway']
P=sorted({r['place'] for r in A}); ia=np.array([P.index(r['place']) for r in A]); xy=lambda Z:np.array([[r['x'],r['y']] for r in Z]); D=np.sqrt(((xy(S)[:,None]-xy(A)[None])**2).sum(-1)); near=D.argmin(1); link=np.where(D.min(1)<1000,ia[near],-1)
na,nh,ns=len(A),len(H),len(S); Z=A+H+S; v=np.array([r['v'] for r in Z]); area=np.array([r['area'] for r in Z]); mon=np.array([r['day'][:2] for r in Z]); mi=np.unique(mon,return_inverse=True)[1]
def pid(linked=True): return np.r_[ia,26+np.arange(nh),np.where((link>=0)&linked,link,66+np.arange(ns))]
first=np.array([next(i for i,r in enumerate(A) if r['place']==p and info[r['scene']]['first_of_place']) for p in P]); j60=np.array([info[r['scene']]['judge60'] for r in A])
CL=('rural','residential','city','parking'); CW=np.array([50,14,11,3.])/78; cls=np.array([CL.index(a) if a in CL else -1 for a in area[:na]])
g=np.random.default_rng(20261223); B=2000; K26=g.multinomial(26,np.full(26,1/26),size=B).astype(float); K60=g.multinomial(60,np.full(60,1/60),size=B).astype(float); K125=g.multinomial(125,np.full(125,1/125),size=B).astype(float)
G26=np.zeros((na,26)); G26[np.arange(na),ia]=1; G26/=G26.sum(0)
def make(N,spd=0.,fixed=1.,alike=0.,bad=0.,by=4.,off=0.,cal=None,month=0.,linked=True,heavy=False,hw=1.):
    """N worlds x 243 scenes. spd, fixed: spread that grows with speed (1 at 14.17 m/s) and that does not; alike: share of the variance common to a place; bad: chance of a bad place, by: its factor; off: common offset; cal: factor per area; month: share of the variance common to a month; hw: factor on motorway scenes."""
    p=pid(linked); n=p.max()+1; e=np.sqrt(alike)*g.standard_normal((N,n))[:,p]+np.sqrt(1-alike-month)*(g.standard_t(4,(N,len(Z)))/np.sqrt(2) if heavy else g.standard_normal((N,len(Z))))+np.sqrt(month)*g.standard_normal((N,mi.max()+1))[:,mi]
    s=np.sqrt(fixed**2+(spd*v/14.17)**2); s=s*np.array([(cal or {}).get(a,1.) for a in area]); s=np.where(np.r_[np.zeros(na,bool),np.ones(nh,bool),np.zeros(ns,bool)],hw,1)*s
    f=np.where(g.random((N,n))<bad,by,1.)[:,p] if bad else 1.; return (e*f+off)*s
def bounds(Y,M,a,K=None,df=None):
    """Y, M: worlds x units, mean square and mean; a: weights, sum 1. Value and three upper 95% bounds, total and place."""
    n=a.size; ne=1/np.sum(a*a); q=Y@a; m=M@a; var=np.maximum(q-m*m,1e-12); o={}
    for k,th,inf,d in (('total',q,Y-q[:,None],ne),('place',var,Y-2*m[:,None]*M+(m*m)[:,None]*2-q[:,None],ne-1)):
        se=np.sqrt((a*a*inf**2).sum(1)*ne/(ne-1)); chi=np.sqrt(th*ne/chi2.ppf(.05,d)); lt=np.sqrt(th*np.exp(tdist.ppf(.95,ne-1)*se/th)); o[k]=dict(value=np.sqrt(th),chi=chi,logt=lt,both=np.maximum(chi,lt))
    if K is not None:
        w=K*a; w=w/w.sum(1,keepdims=True); qb=Y@w.T; mb=M@w.T; o['total']['boot']=np.sqrt(np.quantile(qb,.95,axis=1)); o['place']['boot']=np.sqrt(np.quantile(np.maximum(qb-mb**2,0),.95,axis=1))
    return o
def options(e):
    x=e[:,:na]; h=e[:,na:na+nh]; Y=(x*x)@G26; M=x@G26; u=np.full(26,1/26); o={}
    o['60 by hash, scenes separate (old)']=bounds(x[:,j60]**2,x[:,j60],np.full(60,1/60),K60)
    o['125 scenes separate']=bounds(x**2,x,np.full(125,1/125),K125)
    o['(a) 125 scenes, 26 places equal']=bounds(Y,M,u,K26)
    o['(b) one scene per place']=bounds(x[:,first]**2,x[:,first],u,K26)
    y=np.c_[x[:,first],h[:,:34]]; o['(c) 26 + 34 motorway']=bounds(y**2,y,np.full(60,1/60),K60)
    # (d) areas: four classes, cells place x class; weight of a scene = class weight / places with that class / scenes of that place and class
    a=np.zeros(na)
    for c in range(4):
        k=cls==c; pl=ia[k]; cnt=np.bincount(pl,minlength=26); a[k]=CW[c]/len(set(pl))/cnt[pl]
    pw=np.bincount(ia,a,26); T=np.zeros((na,26)); T[np.arange(na),ia]=a/pw[ia]; o['(d) weighted to the 78 areas']=bounds((x*x)@T,x@T,pw,K26); o.setdefault('_neff',{})['d']=1/np.sum(pw**2)
    a=np.zeros(na); r=area[:na]=='rural'
    for k,w in ((r,50/78),(~r,28/78)): pl=ia[k]; cnt=np.bincount(pl,minlength=26); a[k]=w/len(set(pl))/cnt[pl]
    pw=np.bincount(ia,a,26); T=np.zeros((na,26)); T[np.arange(na),ia]=a/pw[ia]; o['(d2) rural 64%, all else 36%']=bounds((x*x)@T,x@T,pw,K26); o['_neff']['d2']=1/np.sum(pw**2)
    # (e) line in speed squared through 26 places and 40 motorway scenes, read at the 78 known speeds; total only
    X2=np.r_[(v[:na]**2)@G26,v[na:na+nh]**2]/14.17**2; w=1/(.5+.5*X2)**2; Q=np.c_[np.ones(66),X2]; t=np.array([1,np.mean(v[na+nh:]**2)/14.17**2]); a=(np.linalg.solve(Q.T@(Q*w[:,None]),Q.T*w)).T@t; YY=np.c_[Y,h**2]; th=np.maximum(YY@a,1e-9); fit=YY@(np.linalg.solve(Q.T@(Q*w[:,None]),Q.T*w)).T@Q.T; se=np.sqrt((a*a*(YY-fit)**2).sum(1)); o['(e1) line in speed², with motorway']=dict(total=dict(value=np.sqrt(th),logt=np.sqrt(th*np.exp(tdist.ppf(.95,40)*se/th)))); o['_neff']['e1']=1/np.sum(a*a)
    return o
def truth(e): s=e[:,na+nh:]; return dict(total=np.sqrt((s*s).mean(1)),place=s.std(1))
WORLDS=[('every scene on its own',{}),
 ('scenes of a place alike (.7)',dict(alike=.7)),
 ('same offset .7 of the spread',dict(off=.7,alike=.3)),
 ('grows with speed (all of it)',dict(spd=1,fixed=.05)),
 ('grows with speed (half), alike .5',dict(spd=1,fixed=1,alike=.5)),
 ('rural 2x the rest',dict(cal=dict(rural=2,highway=2),alike=.3)),
 ('all else 2x rural',dict(cal=dict(city=2,residential=2,parking=2,terminal=2,other_area=2),alike=.3)),
 ('residential 2.5x the rest',dict(cal=dict(residential=2.5),alike=.3)),
 ('terminal 3x the rest',dict(cal=dict(terminal=3),alike=.3)),
 ('drift by month (.5 of the variance)',dict(month=.5)),
 ('heavy tails (t, 4)',dict(heavy=True,alike=.3)),
 ('8% bad places, 4x',dict(bad=.08,by=4,alike=.5)),
 ('4% bad places, 5x',dict(bad=.04,by=5,alike=.5)),
 ('speed + 8% bad, 4x + alike',dict(spd=1,fixed=.5,bad=.08,by=4,alike=.5)),
 ('speed, motorway half as bad',dict(spd=1,fixed=.05,hw=.5))]
if __name__=='__main__':
    print('scored places linked to a ruler place',(link>=0).sum(),'distinct',len(set(link[link>=0]))); print('rms speed: first scenes %.2f, first + 34 motorway %.2f, 78 scored %.2f'%(np.sqrt(np.mean(v[first]**2)),np.sqrt(np.mean(np.r_[v[first],v[na:na+34]]**2)),np.sqrt(np.mean(v[na+nh:]**2))))
    N=int(sys.argv[1]); out={}
    for lk in (True,False):
        print('\n==== a ruler place and the scored place at the same spot share the place part' if lk else '\n==== ruler places and scored places unrelated')
        for name,k in WORLDS:
            e=make(N,linked=lk,**k); t=truth(e); o=options(e); ne=o.pop('_neff'); out[f'{name}|{lk}']={}
            print('--',name)
            for q,b in o.items():
                r={}
                for part in b:
                    for m in ('boot','chi','logt','both'):
                        if m in b[part]: x=b[part][m]/t[part]; r[f'{part}.{m}']=(float(np.mean(x>=1)),float(np.mean(x)))
                out[f'{name}|{lk}'][q]=r; print('  %-36s'%q,' '.join('%s %.2f %.2fx'%(a.replace('total','T').replace('place','P'),*z) for a,z in r.items()))
    print(ne); json.dump(out,open(W+'simr.json','w'),indent=1)
