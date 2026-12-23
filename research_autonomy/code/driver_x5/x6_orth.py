"""Orthogonality: the error of the best possible reader cannot be predicted from anything computed from the photo. Can we predict the frozen ensemble's error (about the set mean) from its own predicted distance, the gap between lines, and MoGe-2's distance to the ensemble? Ridge-free least squares, trained on the other sets, scored on the left-out set."""
import math, sys, statistics as st
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x4_shared as X, x5_c1 as C, x5_c1b as Q, x5_claim as K
F=st.fmean
def solve(A,b):
    n=len(b); M=[r[:]+[y] for r,y in zip(A,b)]
    for i in range(n):
        p=max(range(i,n),key=lambda r:abs(M[r][i])); M[i],M[p]=M[p],M[i]
        for r in range(n):
            if r!=i: f=M[r][i]/M[i][i]; M[r]=[x-f*y for x,y in zip(M[r],M[i])]
    return [M[i][n]/M[i][i] for i in range(n)]
def main(argc,*argv):
    Z=Q.dist(); E=C.ens(); D={}
    mem=defaultdict(dict)
    import tarfile,re,json
    t=tarfile.open(X.B+'results/r4_C1/dimed_ensemble.tgz')
    for m in X.MEM:
        for ds in C.SETS:
            for l in t.extractfile(f'results/main/{m}/{ds}.jsonl'):
                f=re.search(rb'"filename":\s*"([^"]+)"',l).group(1).decode()
                if ds=='ETH3D' and X.locked(X.group(ds,f)): continue
                s=json.loads(l)['metric_scale']; s and s>0 and mem[ds,f].__setitem__(m,-math.log(s))
    G1={(k[0],k[2]):v for k,v in X.gate().items() if len(v)==5}
    for f in C.SETS+C.FR:
        v=[]
        for d in C.load(f):
            q=next((mem[f,a] for a in (d['id'],d['id'].replace('__','/'),d['id']+'.png',d['id'].rsplit('.',1)[0]) if (f,a) in mem),None) or next((x for (g,i),x in G1.items() if i==d['id'] and g.lower().startswith(f[:4].lower())),None); z=Z.get((f,d['id']))
            if q and z and all(m in q for m in X.MEM): e=F([q[m] for m in X.MEM]); v.append((d['w'],e,[math.log(z)+e,(q['unidepth_v2']+q['unik3d']-q['metricanything_pointmap']-q['foundationgeo'])/2,d['old']-e]))
        if len(v)>20:
            s=sum(w for w,_,_ in v); w=[x/s for x,_,_ in v]; mu=sum(a*e for a,(_,e,_) in zip(w,v)); mx=[sum(a*x[j] for a,(_,_,x) in zip(w,v)) for j in range(3)]; D[f]=[(a,e-mu,[x[j]-mx[j] for j in range(3)]) for a,(_,e,x) in zip(w,v)]
    print('sets',{f:len(v) for f,v in D.items()}); nm=['own predicted distance','gap between the lines','MoGe-2 minus ensemble']
    for j in range(3): print('%-24s slope of the error on it, per set:'%nm[j],{f:'%+.2f'%(sum(w*e*x[j] for w,e,x in v)/sum(w*x[j]**2 for w,_,x in v)) for f,v in D.items()})
    for use in ([0],[1],[2],[0,1,2]):
        g=[]
        for h in D:
            A=[[sum(w*x[i]*x[j] for f in D if f!=h for w,_,x in D[f]) for j in use] for i in use]; b=[sum(w*x[i]*e for f in D if f!=h for w,e,x in D[f]) for i in use]; c=solve(A,b); old=sum(w*abs(e) for w,e,_ in D[h]); new=sum(w*abs(e-sum(q*x[i] for q,i in zip(c,use))) for w,e,x in D[h]); g.append((h,1-new/old))
        print('predictors',[nm[i] for i in use],'gain on left-out sets: mean %+.1f%%'%(100*F([x for _,x in g])),{h:'%+.1f'%(100*x) for h,x in g})
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
