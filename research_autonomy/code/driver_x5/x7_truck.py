"""Claim 1, protocol marks M1-M3 on every exposed set, one photo a place (as on trucks: one moment) and three photos a place (on foot). Then trucks: what the marks do if they behave like each set, with ruler .02 and .03, and with the lens part of both lines scaled by h (a 65 degree cut makes the lens ordinary)."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y
rng=np.random.default_rng(12)
rk=lambda X:np.argsort(np.argsort(X,1),1).astype(float)
def stats(a,b):
    """rows = draws"""
    v=((a*a+b*b)/2).mean(1); c=(a*b).mean(1)/v; A=a-a.mean(1,keepdims=True); B=b-b.mean(1,keepdims=True); vp=((A*A+B*B)/2).mean(1); cp=(A*B).mean(1)/vp; R,S=rk(a),rk(b); R-=R.mean(1,keepdims=True); S-=S.mean(1,keepdims=True); r=(R*S).sum(1)/np.sqrt((R*R).sum(1)*(S*S).sum(1)); return c,cp,r,v,vp
def marks(a,b,taus,B=300):
    n=len(a); i=np.vstack([np.arange(n),rng.integers(n,size=(B,n))]); c,cp,r,v,vp=stats(a[i],b[i]); lo=lambda x:np.percentile(x[1:],2.5); hi=lambda x:np.percentile(x[1:],97.5); o=[min(hi(c),hi(cp))<.25]
    for t in taus: m1=lo(np.where(cp>0,np.maximum(np.sqrt(np.maximum(cp,0))-t/np.sqrt(vp),0)**2,0))>=.15; m2=lo(r)>=.15; m3=lo(c-t*t/v)>=.15; o+= [m1,m2,m3,m1 and m2 and m3]
    return [c[0],cp[0],r[0],np.sqrt(v[0]),np.sqrt(vp[0])]+o
def main(argc,*argv):
    D=Y.load(); P={}
    for f,(g,U,K) in D.items(): q=lambda E:np.stack([E[:,[0,1,2]].mean(1),E[:,[3,4]].mean(1)],1); P[f]=([np.flatnonzero(g==j) for j in range(g.max()+1)],q(U),q(K))
    def draw(f,n,q,h=1):
        ix,U,K=P[f]; X=K+h*(U-K); return np.array([X[rng.choice(ix[j],size=min(q,len(ix[j])),replace=False)].mean(0) for j in rng.integers(len(ix),size=n)]).T
    for lab,n,q in(('78 places, one photo each',78,1),('121 places, three photos each',121,3)):
        print(lab,'| c, c_place, rank, spread, spread of place part | refuted | ruler .02: M1 M2 M3 all | ruler .03: M1 M2 M3 all'); T=[]
        for f in P:
            o=np.mean([marks(*draw(f,n,q),(.02,.03)) for _ in range(150)],0); T.append(o); print('  %-10s'%f,' '.join('%+.2f'%x for x in o[:3]),'%.3f %.3f'%tuple(o[3:5]),'| %.2f |'%o[5],' '.join('%.2f'%x for x in o[6:10]),'|',' '.join('%.2f'%x for x in o[10:]))
        print('  mean of ten: refuted %.2f, pass at .02 %.2f, pass at .03 %.2f'%(np.mean([t[5] for t in T]),np.mean([t[9] for t in T]),np.mean([t[13] for t in T])))
    print('lens part scaled, 78 places, one photo: c / c_place / refuted / pass at .02 / pass at .03')
    for f in('KITTI','DDAD','RELLIS-3D','DIODE','FIORD'):
        print('  %-10s'%f,' | '.join('lens x%.2f: %+.2f %+.2f %.2f %.2f %.2f'%(h,*(lambda o:(o[0],o[1],o[5],o[9],o[13]))(np.mean([marks(*draw(f,78,1,h),(.02,.03)) for _ in range(100)],0))) for h in(0,.25,.5,1)))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
