"""Seven sets: gain over MoGe-2 without and with camera, leaving out one set at a time, and MoGe-2 with only its lens replaced by the four models' mean lens part."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y, x7_cam as C
def main(argc,*argv):
    D={f:v for f,v in Y.load().items()}; E={f:(np.array([C.pl(g,np.abs(U[:,j])).mean() for j in range(5)]),np.array([C.pl(g,np.abs(K[:,j])).mean() for j in range(5)]),C.pl(g,np.abs(U[:,0]+.0407)).mean()) for f,(g,U,K) in D.items()}
    rng=np.random.default_rng(1)
    for out in [None]+Z.SETS:
        S=[f for f in Z.SETS if f!=out]; a,b=np.mean([E[f][0] for f in S],0),np.mean([E[f][1] for f in S],0); c=np.mean([E[f][2] for f in S]); print('without %-9s no camera'%out,np.round(100*(1-a/a[0])[1:],1),'constant %.1f'%(100*(1-c/a[0])),'| camera',np.round(100*(1-b/b[0])[1:],1))
    S=[f for f in Z.SETS if f!='KITTI']; A=[];B=[]
    for f in S:
        g,U,K=D[f]; W=C.bt(g.max()+1); A.append(W@np.stack([C.pl(g,np.abs(U[:,j])) for j in range(5)],1)); B.append(W@np.stack([C.pl(g,np.abs(K[:,j])) for j in range(5)],1))
    a,b=np.mean(A,0),np.mean(B,0)
    for j in range(1,5):
        x,y=100*(1-a[:,j]/a[:,0]),100*(1-b[:,j]/b[:,0]); d=x-y; print('without KITTI',Z.SH[j],'no camera %+.1f [%+.1f,%+.1f] camera %+.1f [%+.1f,%+.1f] fall %+.1f [%+.1f,%+.1f]'%(x[0],*np.percentile(x[1:],[2.5,97.5]),y[0],*np.percentile(y[1:],[2.5,97.5]),d[0],*np.percentile(d[1:],[2.5,97.5])))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
