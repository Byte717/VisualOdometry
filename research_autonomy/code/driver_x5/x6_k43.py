"""Power of K43, pure Python. Linear world: in family f the needed correction (variance 1 about the family mean) = x.w_f + noise, w_f = w + d_f. a = |w|^2 shared, b = E|d_f|^2 family-specific.
Mix of k families: w_hat = mean of w_f + estimation noise. Left-out family h: slope W = w_hat.w_h, correlation r = W/|w_hat|, r with sampling noise from n_h places."""
import math, random, statistics as st, sys
G=random.Random(1); F=st.fmean; dot=lambda x,y:sum(a*b for a,b in zip(x,y)); nor=lambda x:math.sqrt(dot(x,x))
def world(a,b,p,k):
    w=[G.gauss(0,1) for _ in range(p)]; s=math.sqrt(a)/nor(w); return [[x*s+G.gauss(0,math.sqrt(b/p)) for x in w] for _ in range(k)]
def run(W,mixes,n,est,p):
    o={}
    for M in mixes:
        wh=[F([W[f][i] for f in M])+G.gauss(0,math.sqrt(est/p)) for i in range(p)]; q=nor(wh)
        for h in range(len(W)):
            if h not in M: r=max(-.99,min(.99,dot(wh,W[h])/q)); r=math.tanh(math.atanh(r)+G.gauss(0,1)/math.sqrt(n[h]-3)); o[M,h]=(r*q,r)
    return o
def diff(o,k1,k2,K,j):
    d=[]
    for h in range(K):
        A=[v[j] for (M,t),v in o.items() if t==h and len(M)==k1]; B=[v[j] for (M,t),v in o.items() if t==h and len(M)==k2]
        if A and B: d.append(F(B)-F(A))
    return F(d)
def main(argc,*argv):
    n8=[381,332,175,648,692,205,145,300]
    des={'today: 5 families, 2 against 4':(5,n8[:5],[(i,(i+1)%5) for i in range(5)],[tuple(j for j in range(5) if j!=i) for i in range(5)],1),'8 families, 2 against 6':(8,n8,[(i,(i+1)%8) for i in range(8)],[tuple(sorted((i+j)%8 for j in range(6))) for i in range(8)],math.log2(3))}
    N=int(argv[1]) if argc>1 else 300
    for a,b,lab in ((0.,.30,'nothing shared'),(.095,.205,'fits C1'),(.20,.10,'mostly shared'),(.05,.55,'very family-specific')):
        lim=lambda k:a/math.sqrt(a+b/k)
        print('%s: a %.3f b %.3f; expected r with 2, 4, 7, 50 families: %.2f %.2f %.2f %.2f; best cut of the within-set error with endless families %.1f%%'%(lab,a,b,lim(2),lim(4),lim(7),lim(50),100*(1-math.sqrt(1-a))))
        for p in (8,30):
            for d,(K,n,m1,m2,dbl) in des.items():
                k1,k2=len(m1[0]),len(m2[0]); X=[]
                for _ in range(N): o=run(world(a,b,p,K),m1+m2,n,.03,p); X.append((diff(o,k1,k2,K,0)/dbl,diff(o,k1,k2,K,1)/dbl,F([v[0] for (M,h),v in o.items() if len(M)==k2])))
                c=lambda i:[x[i] for x in X]; print('   directions %2d, %-31s rise per doubling: slope %+.3f (sd %.3f), correlation %+.3f (sd %.3f) | my mark passes %.2f | correlation rise > 0 by 2 sd of this world %.2f'%(p,d,F(c(0)),st.pstdev(c(0)),F(c(1)),st.pstdev(c(1)),F([x[0]>=.085 and x[2]>=.15 for x in X]),F([x[1]>=2*st.pstdev(c(1)) for x in X])))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
