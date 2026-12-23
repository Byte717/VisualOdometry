"""What could C1's correction add to the ensemble? Exposed seven sets. Ensemble with its own best constant (chosen on the other sets) is the baseline. Candidate: ensemble + g * (C1's correction), g and constant chosen on the other sets; then the best g per set in hindsight."""
import math, sys, statistics as st
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_c1 as C
F=st.fmean
def main(argc,*argv):
    E=C.ens(); D={}
    for f in C.SETS+['ZEDD','RELLIS-3D','FIORD']:
        v=[]
        for d in C.load(f):
            e=next((E[f,a] for a in (d['id'],d['id'].replace('__','/'),d['id']+'.png',d['id'].rsplit('.',1)[0]) if (f,a) in E),None)
            if e is not None: v.append((d['w'],e,d['a']))
        if v: s=sum(w for w,_,_ in v); D[f]=[(w/s,e,a) for w,e,a in v]
    err=lambda f,g,c: sum(w*abs(e+g*a+c) for w,e,a in D[f]); grid=[i/20 for i in range(-10,21)]; cs=[i/100 for i in range(-12,13,1)]
    b=[];n=[];h=[]
    for f in D:
        o=[x for x in D if x!=f]; c0=min(cs,key=lambda c:F([err(x,0,c) for x in o])); g,c=min(((g,c) for g in grid for c in cs),key=lambda q:F([err(x,*q) for x in o])); mu=sum(w*e for w,e,_ in D[f]); ma=sum(w*a for w,_,a in D[f]); cov=sum(w*(e-mu)*(a-ma) for w,e,a in D[f])/math.sqrt(sum(w*(e-mu)**2 for w,e,_ in D[f])*sum(w*(a-ma)**2 for w,_,a in D[f]))
        b.append(err(f,0,c0)); n.append(err(f,g,c)); gh=min(grid,key=lambda g:err(f,g,c0)); h.append(err(f,gh,c0)); print('%-9s ensemble %.4f, with constant %+.2f %.4f; with C1 (g %.2f, c %+.2f) %.4f; g best in hindsight %.2f gives %.4f; correlation of C1\'s correction with the ensemble\'s needed correction %+.2f'%(f,err(f,0,0),c0,b[-1],g,c,n[-1],gh,h[-1],-cov))
    print('macro: baseline %.4f, with C1 %.4f (gain %+.1f%%), hindsight per set %+.1f%%'%(F(b),F(n),100*(1-F(n)/F(b)),100*(1-F(h)/F(b))))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
