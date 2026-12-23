"""Claim 2, second control: the gain over MoGe-2 without the camera minus the gain with the true camera ("fall", in points of ln error ratio x100). Per set, then the share of made-up fresh sets where the fall is shown (lower bound > 0 and point >= 5), with the truth moved by 0, -t, +t, whole or half lens error."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y, x7_cam as C
rng=np.random.default_rng(41); J={'MetricA':1,'FoundG':2,'UniK3D':4}; k=.0407
def fall(u,c,W,j,t):
    e=lambda x:W@np.abs(x+t); U=np.log(e(u[:,0])/e(u[:,j])); K=np.log(e(c[:,0])/e(c[:,j])); q=lambda x:(100*x[0],*(100*np.percentile(x[1:],[2.5,97.5]))); return q(U-K),q(U),q(K)
def main(argc,*argv):
    D=Y.load(); IX={f:[np.flatnonzero(g==j) for j in range(g.max()+1)] for f,(g,_,_) in D.items()}
    print('per set (places equal): fall [95%] for',list(J))
    for f,(g,U,K) in D.items():
        # abs error per photo, averaged in a place
        n=g.max()+1; W=C.bt(n); a,b=np.stack([C.pl(g,np.abs(U[:,j])) for j in range(5)],1),np.stack([C.pl(g,np.abs(K[:,j])) for j in range(5)],1); s=''
        for m,j in J.items(): x=100*(np.log((W@a[:,0])/(W@a[:,j]))-np.log((W@b[:,0])/(W@b[:,j]))); s+=' %s %+4.0f [%+4.0f,%+4.0f]'%(m,x[0],*np.percentile(x[1:],[2.5,97.5]))
        print('  %-10s'%f,s)
    for lab,n,q,FS in(('roads, 78 places, one photo',78,1,('KITTI','DDAD','RELLIS-3D','FIORD')),('on foot, 121 places, three photos',121,3,('NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD','FIORD')),('on foot, 85 places',85,3,('NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD','FIORD'))):
        for h in(1,.5):
            T=[]
            for f in FS:
                _,U,K=D[f]; X=K+h*(U-K); r=[]
                for _ in range(120):
                    I=[rng.choice(IX[f][j],size=min(q,len(IX[f][j])),replace=False) for j in rng.integers(len(IX[f]),size=n)]; u,c=np.array([X[i].mean(0) for i in I]),np.array([K[i].mean(0) for i in I]); W=C.bt(n,250); o=[]
                    for m,j in J.items():
                        v=[fall(u,c,W,j,t) for t in(0,-.02,.02,-.03,.03)]; ok=lambda z:z[0][0]>=5 and z[0][1]>0; o+=[ok(v[0]),ok(v[1]) and ok(v[2]) and ok(v[0]),ok(v[3]) and ok(v[4]) and ok(v[0]),v[0][0][2]<5]
                    r.append(o)
                T.append(np.mean(r,0))
            print(lab,'lens x%.1f'%h,'| per model: shown plain, with ruler .02, .03, refuted (upper < 5)')
            for f,x in zip(FS,T): print('   %-10s'%f,' | '.join(m+' '+' '.join('%.2f'%y for y in x[4*i:4*i+4]) for i,m in enumerate(J)))
            m=np.mean(T,0); print('   mean      ',' | '.join(' '.join('%.2f'%y for y in m[4*i:4*i+4]) for i in range(3)))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
