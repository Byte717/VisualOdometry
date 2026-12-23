"""As pow.py, new lines, M3 as written and M3 that must also hold with the truth moved by tau both ways; lens error whole and half. Then c of FoundationGeo with each line on the exposed sets."""
import sys, numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code'); sys.dont_write_bytecode=True
import x6_score as S
Z=np.load('e.npz'); R=150; OUT={}
def fresh(g,s,n,q,h):
    e,p=Z[s+'/e'],Z[s+'/p']; e=e[1]+h*(e[0]-e[1]); k=p.max()+1; return np.array([e[:,g.choice(i,min(q,len(i)),replace=False)].mean(1) for i in(np.flatnonzero(p==j) for j in g.integers(k,size=n))])
for kind,n,q,sets in(('roads',78,2,['KITTI','DDAD','RELLIS-3D','FIORD']),('foot',105,3,['NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD'])):
    for s in sets:
        l=[]
        for h in(1,.5):
            for tau in(.02,.03):
                o=[]
                for r in range(R):
                    g=np.random.default_rng([6,r,n]); X=fresh(g,s,n,q,h); a,b=X[:,:2].mean(1),X[:,2:4].mean(1); W=S.draws(np.arange(n),r,300); T=dict(tau_total=tau,tau_place=tau); t=S.stats(a,b,W,T); v=S.verdict(t); lo=[S.stats(a+d,b+d,W,T)['M3'][1] for d in(-tau,tau)] if v['verdict']=='pass' else [0]
                    o.append([v['verdict']=='pass',v['verdict']=='pass' and min(lo)>=.15,v['verdict']=='refuted',{'M1','M2'}<=set(v['marks_held'])])
                m=np.mean(o,0); OUT.setdefault((kind,h,tau),[]).append(m); l.append('lens x%.1f t%.2f: pass %.2f, tight %.2f, ref %.2f, M1+M2 %.2f'%(h,tau,*m))
        print('%-6s%-10s'%(kind,s),' | '.join(l),flush=True)
for h in(1,.5):
    for tau in(.02,.03): a,b=(np.mean(OUT[k,h,tau],0) for k in('roads','foot')); print('lens x%.1f tau %.2f: roads'%(h,tau),np.round(a,2),'foot',np.round(b,2),'both pass %.2f tight %.2f refuted somewhere %.2f'%(a[0]*b[0],a[1]*b[1],1-(1-a[2])*(1-b[2])))
print('FoundationGeo with a line: c, c_place, no camera')
for s in('NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER','ZEDD','RELLIS-3D','FIORD'):
    e,p=Z[s+'/e'][0],Z[s+'/p']; X=np.array([np.bincount(p,x)/np.bincount(p) for x in e]).T; f=X[:,4]; one=np.ones((3,len(X))); print('  %-10s'%s,' '.join('%s %+.2f %+.2f |'%(k,*(lambda t:(t['c'][0],t['c_place'][0]))(S.stats(a,b,one))) for k,a,b in(('FG-MoGe',f,X[:,:2].mean(1)),('FG-Uni',f,X[:,2:4].mean(1)),('MoGe-Uni',X[:,:2].mean(1),X[:,2:4].mean(1)))),'averages MoGe %+.3f Uni %+.3f FG %+.3f'%(X[:,:2].mean(),X[:,2:4].mean(),f.mean()))
