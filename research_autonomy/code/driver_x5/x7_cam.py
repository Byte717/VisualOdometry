"""Is the constant a lens repair? Gain of +.0407 for MoGe-2 without and with the true camera, per set, places equal; same for the four published models raw. Then the power of the claim-2 marks for a fresh set drawn from each exposed set, with the ruler off by t against the claim."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y
rng=np.random.default_rng(5); k=.0407
FOV={'NYUv2':61,'KITTI':81,'ETH3D':0,'iBims-1':0,'DDAD':48,'DIODE':60,'HAMMER':0,'ZEDD':38,'RELLIS-3D':38,'FIORD':70}
def pl(g,x): return np.bincount(g,x)/np.bincount(g)
def ci(a,b,W): x=1-(W@a)/(W@b); return x[0],*np.percentile(x[1:],[2.5,97.5])
def bt(n,B=2000): return np.vstack([np.full(n,1/n),rng.multinomial(n,np.full(n,1/n),B)/n])
def main(argc,*argv):
    D=Y.load(); mac=[]
    print('1. gain of +.0407 in % [95%], MoGe-2 alone, no camera | true camera; median offset by place in each')
    for f,(g,U,K) in D.items():
        n=g.max()+1; W=bt(n); o=[]
        for E in(U,K):
            e=E[:,0]; o+= [100*x for x in ci(pl(g,np.abs(e+k)),pl(g,np.abs(e)),W)]+[np.median(pl(g,e))]
        mac.append([pl(g,np.abs(x)).mean() for x in(U[:,0],U[:,0]+k,K[:,0],K[:,0]+k,U[:,1],U[:,2],U[:,3],U[:,4],U[:,1:].mean(1))])
        print('  %-10s n %3d no camera %+5.1f [%+5.1f, %+5.1f] offset %+.3f | true camera %+5.1f [%+5.1f, %+5.1f] offset %+.3f'%(f,n,*o))
    m=np.array(mac); S={'seven':slice(0,7),'Gate 1':slice(7,10),'ten':slice(0,10)}
    for s,i in S.items():
        a=m[i].mean(0); print('  macro %-7s no camera constant %+.1f%%; true camera constant %+.1f%% | raw against MoGe-2: MetricA %+.1f FoundG %+.1f UniD2 %+.1f UniK3D %+.1f, four averaged %+.1f'%(s,100*(1-a[1]/a[0]),100*(1-a[3]/a[2]),*(100*(1-x/a[0]) for x in a[4:])))
    print('  sets where it beats raw MoGe-2: constant %d, MetricA %d, FoundG %d, UniD2 %d, UniK3D %d; worst set: %s'%(*(int((m[:,j]<m[:,0]).sum()) for j in(1,4,5,6,7)),np.round([100*(1-m[:,j]/m[:,0]).min() for j in(1,4,5,6,7)])))
    print('2. fresh set = one exposed set; one photo a place (roads, 78) or mean of up to three (on foot, 121). N1: gain >= 3%, lower > 0, also with the truth t nearer')
    for lab,n,q in(('78 places, one photo',78,1),('121 places, three photos',121,3)):
        T=[]
        for f,(g,U,K) in D.items():
            ix=[np.flatnonzero(g==j) for j in range(g.max()+1)]; r=[]
            for _ in range(200):
                P=[rng.choice(ix[j],size=min(q,len(ix[j])),replace=False) for j in rng.integers(len(ix),size=n)]; u=np.array([U[p,0].mean() for p in P]); c=np.array([K[p,0].mean() for p in P]); W=bt(n,300); h=[]
                for t in(0,.02,.03): x=ci(np.abs(u+t+k),np.abs(u+t),W); h+= [x[0]>=.03 and x[1]>0]
                x0=ci(np.abs(u+k),np.abs(u),W); xm=ci(np.abs(u-.02+k),np.abs(u-.02),W); y=ci(np.abs(c+k),np.abs(c),W); r.append(h+[x0[2]<.03,xm[2]<.03,y[2]<.03])
            T.append(np.mean(r,0))
        T=np.array(T); print('  '+lab); 
        for f,x in zip(D,T): print('    %-10s N1 plain %.2f, ruler .02 %.2f, ruler .03 %.2f | refuted %.2f, refuted with ruler .02 %.2f | N2 constant useless with camera %.2f'%(f,*x))
        print('    mean       ',np.round(T.mean(0),2))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
