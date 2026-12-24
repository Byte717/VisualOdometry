"""Power of A1+A2 (two lines, no camera), A3 (four and five lines, true camera) and B1/B2 (claim 2). A fresh set is drawn (a) from pooled exposed places, (b) from ONE exposed set taken at random, which keeps that set's own offset. Bootstrap 95% over places."""
import itertools, sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z
rng=np.random.default_rng(7); REP,BOOT=300,400
def places(g,E): n=np.bincount(g); return np.stack([np.bincount(g,E[:,j])/n for j in range(E.shape[1])],1)
def boot(n): return np.vstack([np.full(n,1/n),rng.multinomial(n,np.full(n,1/n),BOOT)/n])
q=lambda x:(x[0],*np.percentile(x[1:],[2.5,97.5]))
def two(L):
    W=boot(len(L)); a,b=L.T; va,vb,ab=W@(a*a),W@(b*b),W@(a*b); c=ab/((va+vb)/2); return q(c),q(1-np.sqrt((va+vb+2*ab)/4)/((np.sqrt(va)+np.sqrt(vb))/2))
def last(L):
    """share of the promised gain that the last line brings, averaged over which one is last"""
    k=L.shape[1]; W=boot(len(L)); P=np.einsum('ni,nj->nij',L,L).reshape(len(L),-1); S=(W@P).reshape(-1,k,k); v=np.einsum('bii->bi',S); full=np.sqrt(S.sum((1,2)))/k; ful0=np.sqrt(v.sum(1))/k; r=[]; p=[]
    for j in range(k): i=[x for x in range(k) if x!=j]; r.append(np.sqrt(S[:,i][:,:,i].sum((1,2)))/(k-1)); p.append(np.sqrt(v[:,i].sum(1))/(k-1))
    return q(1-full/np.mean(r,0)),q((1-full/np.mean(r,0))/(1-ful0/np.mean(p,0)))
def main(argc,*argv):
    U=Z.load(); PU={f:places(*x) for f,x in U.items()}; LU={f:np.stack([p[:,[0,1,2]].mean(1),p[:,[3,4]].mean(1)],1) for f,p in PU.items()}
    print('A. two lines, no camera, exposed sets as they are')
    for f,L in LU.items(): c,g=two(L); print('  %-10s n %3d c %.2f [%.2f, %.2f] gain of two lines %4.1f%% [%4.1f, %4.1f]'%(f,len(L),*c,*(100*x for x in g)))
    foot=[f for f in LU if f not in('NYUv2','KITTI','DDAD')]; pool={'on foot':foot,'driving':['KITTI','DDAD'],'homes':['NYUv2','iBims-1']}
    ok=lambda L:(lambda c,g:(c[1]>=.10,g[0]>=.05 and g[1]>0,c[1]>=.25))(*two(L)); res={}
    for lab,ns in(('on foot',(56,70,85,121)),('driving',(78,)),('homes',(70,120,150))):
        big=[f for f in pool[lab] if len(LU[f])>=10]
        for n in ns:
            for kind in('pooled','one set'):
                o=[]
                for _ in range(REP):
                    L=np.concatenate([LU[f] for f in pool[lab]]) if kind=='pooled' else LU[big[rng.integers(len(big))]]
                    o.append(ok(L[rng.integers(len(L),size=n)]))
                m=np.array(o); res[lab,n,kind]=m; print('  %-8s n %3d %-7s A1 %.2f A2 %.2f both %.2f | wording .25 %.2f'%(lab,n,kind,m[:,0].mean(),m[:,1].mean(),(m[:,0]&m[:,1]).mean(),m[:,2].mean()))
    for kind in('pooled','one set'):
        b=lambda l,n:(res[l,n,kind][:,0]&res[l,n,kind][:,1]).mean(); print('  claim 1 passes everywhere,',kind,': foot 121 + roads 78: %.2f; foot 85 + roads 78: %.2f; with homes 120: %.2f and %.2f'%(b('on foot',121)*b('driving',78),b('on foot',85)*b('driving',78),b('on foot',121)*b('driving',78)*b('homes',120),b('on foot',85)*b('driving',78)*b('homes',120)))
    print('B. true camera, four and five lines (MoGe, Uni, Metric3D-v2, DA3METRIC, Depth Pro 2)')
    K=Z.load([m+'_withK' for m in Z.M]+['metric3d_v2_vitg_withK','da3_metric_withK','depthpro2_withK']); LK={}
    for f,x in K.items(): p=places(*x); LK[f]=np.stack([p[:,:3].mean(1),p[:,3:5].mean(1),p[:,5],p[:,6],p[:,7]],1)
    for f,L in LK.items():
        s='  %-8s n %3d rms per line %s'%(f,len(L),np.round(np.sqrt((L**2).mean(0)),3))
        for k in(4,5): g,r=last(L[:,:k]); s+=' | %d lines: last brings %4.1f%%, share of promise %.2f [%.2f, %.2f]'%(k,100*g[0],*r)
        print(s)
    pk={'on foot':['ETH3D','iBims-1','DIODE','HAMMER'],'driving':['KITTI','DDAD'],'homes':['NYUv2','iBims-1']}
    for lab,ns in(('on foot',(85,121)),('driving',(78,)),('homes',(70,120))):
        big=[f for f in pk[lab] if len(LK[f])>=10]
        for n in ns:
            for kind in('pooled','one set'):
                s='  %-8s n %3d %-7s'%(lab,n,kind)
                for k in(4,5):
                    o=[]
                    for _ in range(REP//2):
                        L=np.concatenate([LK[f] for f in pk[lab]]) if kind=='pooled' else LK[big[rng.integers(len(big))]]
                        g,r=last(L[rng.integers(len(L),size=n)][:,:k]); o.append((r[2]<=.5,r[1]>.5,r[0]))
                    m=np.array(o); s+=' | %d lines: A3 holds %.2f, reversed %.2f, median share %.2f'%(k,m[:,0].mean(),m[:,1].mean(),np.median(m[:,2]))
                print(s)
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
