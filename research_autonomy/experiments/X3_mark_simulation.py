"""P2 (model against baseline + baseline's constant) against P2s (each side gets its own constant from the stop sites). Made-up; constants fitted on 130 separate stop sites that share only the overall bias."""
import numpy as np
S = lambda D: [abs(x).mean(1) for x in D]
r=np.random.default_rng(2); K=7; NS=28
def world(kind,g,bias,sb,sn=.10,ps=.03):
    b=r.normal(bias,sb,K); bs=r.normal(bias,sb,6); mk=lambda bb,n:[(x+r.normal(0,sn,n))[:,None]+r.normal(0,.06,(n,3)) for x in bb]; A=mk(b,NS); T=mk(bs,22); F=[]
    for q in range(2):
        h=max(0,g+r.normal(0,.02)); ap=lambda D:[(x*(1-h) if kind=='true' else x+.05 if kind=='offset' else x)+r.normal(0,ps,(len(x),1)) for x in D]; F.append((ap(A),ap(T)))
    return A,T,F
con=lambda T:-np.median(np.concatenate([x.ravel() for x in T]))
def lohi(A,Bs,m=300):
    a=S(A); y=[S(B) for B in Bs]; g=[100*(1-np.mean([x.mean() for x in q])/np.mean([x.mean() for x in a])) for q in y]; X=np.zeros(m);Y=np.zeros(m)
    for i,u in enumerate(a):
        j=r.integers(len(u),size=(m,len(u))); X+=u[j].mean(1); Y+=np.mean([q[i] for q in y],0)[j].mean(1)
    return min(g)>=3 and np.mean(g)>=5 and np.percentile(1-Y/X,2.5)>0
def main(argc,*argv):
    for bias,sb in ((-.047,.05),(-.047,.02),(0.,.05)):
        print(f'MoGe-2 bias {bias}, spread of set offsets {sb}')
        for kind,g in (('offset',0),('useless',0),('true',.08),('true',.12),('true',.2)):
            n=250; a=b=0
            for _ in range(n):
                A,T,F=world(kind,g,bias,sb); c=con(T); raw=lohi(A,[f[0] for f in F]); AC=[x+c for x in A]
                a+=raw and lohi(AC,[f[0] for f in F]); b+=raw and lohi(AC,[[x+con(f[1]) for x in f[0]] for f in F])
            print(f'  {kind:8s}{g:.2f}  P2 {a/n:.2f}  P2s {b/n:.2f}',flush=True)
    return 0
if __name__=='__main__':
    a=__import__('sys').argv; exit(main(len(a),*a))
