"""Claim 2 marks on exposed sets redrawn as fresh ones (n places, q photos). B1: MoGe-2 + .0407 against MoGe-2, gain >= 3 %, lower bound > 0, also with the truth moved NEARER by tau. B2: 100*(ln ratio without camera - with), MetricAnything against MoGe-2, >= 5, lower > 0, truth moved both ways. Then: set-to-set spread of the B1 gain, and which MoGe-2 average makes B1 pass."""
import numpy as np
Z=np.load('e.npz'); C=.0407; R=100; B=300
def fresh(g,s,n,q):
    e,p=Z[s+"/e"],Z[s+"/p"]; e=np.stack([(e[0]+e[1])/2,e[1]]); k=p.max()+1; return [e[:,:,g.choice(i,min(q,len(i)),replace=False)] for i in (np.flatnonzero(p==j) for j in g.integers(k,size=n))]
ab=lambda P,h,c=0:np.array([np.abs(x+h+c).mean(2) for x in P])            # places x (U,K) x models
def b1(P,W,h):
    a,b=ab(P,h,C)[:,0,0],ab(P,h)[:,0,0]; r=100*(1-(W@a)/(W@b)); return r[0],*np.percentile(r[1:],[2.5,97.5])
def b2(P,W,h):
    x=ab(P,h); m=W@x.reshape(len(x),-1); m=m.reshape(-1,2,5); r=100*(np.log(m[:,1,1]/m[:,1,0])-np.log(m[:,0,1]/m[:,0,0])); return r[0],*np.percentile(r[1:],[2.5,97.5])
tot={}
for kind,n,q,sets in(('roads',78,2,['KITTI','DDAD','RELLIS-3D','FIORD']),('foot',105,3,['NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD'])):
    for s in sets:
        o=[]; gg=[]
        for r in range(R):
            g=np.random.default_rng([3,r,n]); P=fresh(g,s,n,q); W=np.vstack([np.ones(n),g.multinomial(n,np.full(n,1/n),B)])/n; l=[]
            u=b1(P,W,0); w=b2(P,W,0); gg.append(u[0])
            for t in(.02,.03):
                d=b1(P,W,t); f=b1(P,W,-t); v=[b2(P,W,-t),b2(P,W,t)]; ok1=u[0]>=3 and u[1]>0 and d[0]>=3 and d[1]>0; ok2=all(x[0]>=5 and x[1]>0 for x in(w,*v)); l+=[ok1,f[2]<3,ok2,max(x[2] for x in(w,*v))<5]
            o.append(l)
        m=np.mean(o,0); tot.setdefault(kind,[]).append(m); print('%-6s %-10s B1 gain %+.1f sd over redraws %.1f | t.02 B1 pass %.2f ref %.2f, B2 pass %.2f ref %.2f | t.03 B1 %.2f %.2f, B2 %.2f %.2f'%(kind,s,np.mean(gg),np.std(gg),*m),flush=True)
a,b=np.mean(tot['roads'],0),np.mean(tot['foot'],0); print('both sets t.02: B1 %.2f B2 %.2f | t.03: B1 %.2f B2 %.2f; refuted somewhere t.02 B1 %.2f B2 %.2f'%(a[0]*b[0],a[2]*b[2],a[4]*b[4],a[6]*b[6],1-(1-a[1])*(1-b[1]),1-(1-a[3])*(1-b[3])))
G=[100*(1-np.mean(np.bincount(Z[s+'/p'],abs(Z[s+'/e'][0,0]+C))/np.bincount(Z[s+'/p']))/np.mean(np.bincount(Z[s+'/p'],abs(Z[s+'/e'][0,0]))/np.bincount(Z[s+'/p']))) for s in('NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER','ZEDD','RELLIS-3D','FIORD')]; print('B1 gain per set',np.round(G,1),'mean %.1f, spread between sets %.1f, two-set mean +- %.1f'%(np.mean(G),np.std(G,ddof=1),np.std(G,ddof=1)/2**.5))
g=np.random.default_rng(0); x=g.standard_normal(400000)
for sd in(.08,.12): print('normal errors, spread',sd,{m:round(100*(1-np.abs(sd*x+m+C).mean()/np.abs(sd*x+m).mean()),1) for m in(-.08,-.06,-.04,-.03,-.02,-.01,0,.02)})
