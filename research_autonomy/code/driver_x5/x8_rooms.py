"""K46: how few scored blocks of photos (NYUv2, real line errors with true camera) still answer? Made-up reader as in x7_k46. Also: rooms needed until a reader with p free numbers stops improving."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y
rng=np.random.default_rng(8)
def main(argc,*argv):
    g0,U,K=Y.load()['NYUv2']; E=K; A=E[:,[0,1]].mean(1); B=E[:,[3,4]].mean(1); n0=g0.max()+1; print('photos',len(g0),'blocks',n0)
    for n in(30,50,82,150,300):
        s='blocks %3d:'%n
        for sd in(.06,.10):
            for R in(1,.75,.25,0):
                hit=[]
                for _ in range(150):
                    pick=rng.integers(0,n0,n) if n>n0 else rng.permutation(n0)[:n]; idx=[np.flatnonzero(g0==i) for i in pick]; g=np.repeat(np.arange(n),[len(i) for i in idx]); k=np.concatenate(idx)
                    a,b=A[k]-A[k].mean(),B[k]-B[k].mean(); m=(a+b)/2; N=len(k); c=np.bincount(g); S=lambda x:np.bincount(g,x); P0=((A-A.mean())*(B-B.mean())).mean(); M0=(((A+B)/2-(A+B).mean()/2)**2).mean()
                    base=R*P0/M0*m; left=np.sqrt(max(sd**2-base.var(),1e-6)); r=base+left*(np.sqrt(.5)*rng.normal(size=n)[g]+np.sqrt(.5)*rng.normal(size=N))
                    W=rng.multinomial(n,np.full(n,1/n),300); T=W@c; f=lambda x,y:(W@S(x*y))/T-(W@S(x))*(W@S(y))/T**2; l,h=np.percentile(f(r,m)/np.maximum(f(a,b),1e-6),[2.5,97.5]); hit.append(l>=.5 if R>.5 else h<=.5)
                s+=' e%.2f R%.2f %.2f'%(sd,R,np.mean(hit))
        print(s)
    for p in(10,30,60): print('free numbers',p,'rooms until the last doubling brings <5%%: %d'%next(n for n in range(10,5000,5) if 1-np.sqrt((1+p/n)/(1+2*p/n))<.05))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
