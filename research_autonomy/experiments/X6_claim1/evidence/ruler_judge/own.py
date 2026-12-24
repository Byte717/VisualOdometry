"""Judge's own check of the truck ruler bound. Made-up errors on the real layout; scored places = the 75 left after D57."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import json, numpy as np
from scipy.stats import chi2
g=np.random.default_rng(77); O=json.load(open('/private/tmp/claude-501/s/926784174036/scratchpad/ruler_judge/rows.json'))
A=sorted([r for r in O if r['cand'] and r['area']!='highway'],key=lambda r:r['place']); H=[r for r in O if r['cand'] and r['area']=='highway']; S=[r for r in O if not r['cand'] and r['area']!='highway' and not r['drop']]
na,nh,ns=len(A),len(H),len(S); Z=A+H+S; v=np.array([r['v'] for r in Z]); area=np.array([r['area'] for r in Z]); pl=np.unique([r['place'] for r in A],return_inverse=True)[1]; cnt=np.bincount(pl); u=1/cnt[pl]/26
xy=lambda Q: np.array([r['x'][:2] for r in Q]); D=np.linalg.norm(xy(S)[:,None]-xy(A)[None],axis=-1); near=np.where(D.min(1)<1000,pl[D.argmin(1)],-1)
pid=np.r_[pl,26+np.arange(nh),np.where(near>=0,near,66+np.arange(ns))]; first=np.array([np.flatnonzero(pl==p)[0] for p in range(26)]); np_=pid.max()+1
def world(N,alike=0,speed=0.,flat=1.,bad=0.,by=1.,resid=1.,town=1.,moto=1.,shift=0.):
    s=np.sqrt(flat**2+(speed*v/14.3)**2)*np.where(area=='residential',resid,1)*np.where((area!='rural')&(area!='highway'),town,1); s=np.where((np.arange(len(Z))>=na)&(np.arange(len(Z))<na+nh),moto,1)*s
    e=np.sqrt(alike)*g.standard_normal((N,np_))[:,pid]+np.sqrt(1-alike)*g.standard_normal((N,len(Z)))
    if bad: e=e*np.where(g.random((N,np_))<bad,by,1)[:,pid]
    return e*s+shift
def bnd(Y,M,B=1000):
    """Y, M: worlds x units (mean square and mean of each unit), units equal. value, redraw bound of x6_truth.py, bell bound, larger."""
    N,n=Y.shape; K=g.multinomial(n,np.full(n,1/n),size=B)/n; q=Y.mean(1); m=M.mean(1); qb=Y@K.T; mb=M@K.T; o={}
    for k,t,b,df in (('total',q,qb,n),('place',q-m*m,np.maximum(qb-mb**2,1e-12),n-1)): r=t/np.quantile(np.sqrt(b),.05,axis=1)*n/(n-1); c=np.sqrt(t*n/chi2.ppf(.05,df)); o[k]=(np.sqrt(t),r,c,np.maximum(r,c))
    return o
def byplace(x): P=np.zeros((na,26)); P[np.arange(na),pl]=1/cnt[pl]; return (x*x)@P,x@P
W=[('calm',{}),('places alike .7',dict(alike=.7)),('half speed',dict(speed=1,alike=.5)),('all speed',dict(speed=1,flat=.05)),('town 2x',dict(town=2,alike=.3)),('residential 2.5x',dict(resid=2.5,alike=.3)),('8% bad 4x',dict(bad=.08,by=4,alike=.5)),('4% bad 5x',dict(bad=.04,by=5,alike=.5)),('common shift .7',dict(shift=.7,alike=.3)),('speed, motorway half',dict(speed=1,flat=.05,moto=.5))]
if __name__=='__main__':
    print('n',na,nh,ns,'scored linked to a ruler place',(near>=0).sum()); print('factor total, place:',{n:(round(float(np.sqrt(n/chi2.ppf(.05,n))),3),round(float(np.sqrt(n/chi2.ppf(.05,n-1))),3)) for n in (10,13,15,18,20,22,24,26,60)})
    N=2000
    print('cover (mean bound/true), total then place'); f=lambda b,t:'%.2f %.2f'%((b>=t).mean(),(b/t).mean())
    for n,k in W:
        e=world(N,**k); s=e[:,na+nh:]; t=dict(total=np.sqrt((s*s).mean(1)),place=s.std(1)); x=e[:,:na]; a=bnd(*byplace(x)); b=bnd(x[:,first]**2,x[:,first]); c125=bnd(x*x,x); y=np.c_[x[:,first],e[:,na:na+34]]; c=bnd(y*y,y)
        print('%-22s'%n,'| (a) redraw',f(a['total'][1],t['total']),'bell',f(a['total'][2],t['total']),'larger',f(a['total'][3],t['total']),'place',f(a['place'][3],t['place']),'| (b)',f(b['total'][3],t['total']),'| (c)',f(c['total'][3],t['total']),'| scenes',f(c125['total'][1],t['total']))
    print('places lost: cover of the larger bound for tau_total with n places left; lost at random / the fastest lost first')
    vp=np.array([v[:na][pl==p].mean() for p in range(26)])
    for n,k in (W[0],W[2],W[3],W[6]):
        e=world(N,**k); s=e[:,na+nh:]; t=np.sqrt((s*s).mean(1)); Y,M=byplace(e[:,:na]); r=[]
        for m in (26,22,20,16,10): i=g.permutation(26)[:m]; j=np.argsort(vp)[:m]; r.append('%d: %s / %s'%(m,f(bnd(Y[:,i],M[:,i])['total'][3],t),f(bnd(Y[:,j],M[:,j])['total'][3],t)))
        print('  %-12s'%n,' | '.join(r))
    print('share of worlds where tau_total bound (a) <= .025, true value over the 75 =')
    for T in (.015,.0175,.02,.025,.03):
        r=[]
        for n,k in (W[0],W[1],W[2],W[6]): e=world(N,**k); s=e[:,na+nh:]; a=bnd(*byplace(e[:,:na])); r.append('%.2f'%np.mean(a['total'][3]*T/np.sqrt((s*s).mean(1))<=.025))
        print('  %.4f'%T,r)
