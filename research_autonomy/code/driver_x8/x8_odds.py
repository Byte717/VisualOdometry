"""How the main test can end, both sets together. Own code of the marks in PROTOCOL.md sections 6-8 (new M3); exposed places redrawn as fresh ones. Pass / refuted (counts first) / open per set.
2026-12-23, second version: trucks have 75 places in 55 map cells (D57); CELLS holds the real number of scored places in each 5 x 5 km cell (from the metadata, no photo or laser). Whole cells are redrawn, as in section 6. The first version drew 78 places one by one (git 29d38b2)."""
import sys
import numpy as np
Z=np.load('/private/tmp/claude-501/s/926784174036/scratchpad/judge_x7/e.npz')
CELLS=[4,3]+[2]*15+[1]*38 # 75 places in 55 cells
def redraw(g,s,n,q):
    e,p=Z[s+'/e'][0],Z[s+'/p']; I=[np.flatnonzero(p==j) for j in range(p.max()+1)]
    return np.array([e[:,g.choice(I[j],min(q,len(I[j])),replace=False)].mean(1) for j in g.integers(len(I),size=n)])
def one(a,b,g,taus,units,B=400):
    """units: number of places in each draw unit, in the order of a and b. A draw is a row of weights: how often each place is in it."""
    m=len(units); w=np.repeat(g.multinomial(m,np.full(m,1/m),size=B),units,axis=1).astype(float); n=w.sum(1); f=lambda x:(w*x).sum(1)/n
    def rank(x):
        o=np.argsort(x); r=np.empty_like(w); r[:,o]=np.cumsum(w[:,o],1)-w[:,o]/2; return r # mean rank of equal values, up to a constant
    def cor(x,y): x,y=x-f(x)[:,None],y-f(y)[:,None]; return f(x*y)/np.sqrt(f(x*x)*f(y*y))
    c=lambda x,y:2*f(x*y)/(f(x*x)+f(y*y)); s2=lambda x,y:(f(x*x)+f(y*y))/2; lo=lambda v:np.percentile(v,2.5)
    pa,pb=a-f(a)[:,None],b-f(b)[:,None]; ct,cp,rk=c(a,b),c(pa,pb),cor(rank(a),rank(b)); out=[]
    ref=min(np.percentile(ct,97.5),np.percentile(cp,97.5))<.25
    for t in taus:
        m1=np.maximum(np.sqrt(np.maximum(cp,0))-t/np.sqrt(s2(pa,pb)),0)**2; m3=min(lo(ct-t*t/s2(a,b)),lo(c(a+t,b+t)),lo(c(a-t,b-t)))
        out.append(1 if ref else 0 if min(lo(m1),lo(rk),m3)>=.15 else 2)
    return out
def main(argc,*argv):
    taus=(.02,.025,.03); F={}
    for kind,units,q,sets in(('trucks',CELLS,2,('KITTI','DDAD','RELLIS-3D','FIORD')),('foot',[1]*105,3,('NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD'))):
        T=[]; n=sum(units); print(kind,n,'places in',len(units),'draw units')
        for s in sets:
            v=[]
            for r in range(200):
                g=np.random.default_rng([31,r,n,len(s)]); X=redraw(g,s,n,q); v.append(one(X[:,:2].mean(1),X[:,2:4].mean(1),g,taus,units))
            v=np.array(v); T.append([[np.mean(v[:,i]==x) for x in range(3)] for i in range(3)]); print('%-10s pass/refuted/open at .02 %s at .025 %s'%(s,np.round(T[-1][0],2),np.round(T[-1][1],2)),flush=True)
        F[kind]=np.mean(T,0)
    for i,t in enumerate(taus):
        (p,r,o),(P,R,O)=F['trucks'][i],F['foot'][i]
        print('tau %.3f trucks %s foot %s | both hold %.2f | one holds, other open %.2f | one holds, other refuted %.2f | nothing holds, none refuted %.2f | nothing holds, some refuted %.2f | refuted somewhere %.2f | at least one holds %.2f'%(t,np.round(F['trucks'][i],2),np.round(F['foot'][i],2),p*P,p*O+o*P,p*R+r*P,o*O,r*R+r*O+o*R,1-(1-r)*(1-R),1-(1-p)*(1-P)))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
