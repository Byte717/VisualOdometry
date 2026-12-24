"""Signature of missing information. Best possible reader: error unrelated to its own answer (slope 0) and negatively related to the truth. Added noise: error unrelated to the truth, positively related to the answer (slope var e / var answer). Ensemble and single members, within sets, with intervals over sites."""
import math, random, sys, statistics as st, tarfile, re, json
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x4_shared as X, x5_c1 as C, x5_c1b as Q
F=st.fmean; G=random.Random(4)
def main(argc,*argv):
    Z=Q.dist(); mem=defaultdict(dict); t=tarfile.open(X.B+'results/r4_C1/dimed_ensemble.tgz')
    for m in X.MEM:
        for ds in C.SETS:
            for l in t.extractfile(f'results/main/{m}/{ds}.jsonl'):
                f=re.search(rb'"filename":\s*"([^"]+)"',l).group(1).decode()
                if ds=='ETH3D' and X.locked(X.group(ds,f)): continue
                s=json.loads(l)['metric_scale']; s and s>0 and mem[ds,f].__setitem__(m,-math.log(s))
    G1={k[2]:v for k,v in X.gate().items() if len(v)==5}; R=defaultdict(list)
    for f in C.SETS+C.FR:
        S=defaultdict(list)
        for d in C.load(f):
            q=next((mem[f,a] for a in (d['id'],d['id'].replace('__','/'),d['id']+'.png',d['id'].rsplit('.',1)[0]) if (f,a) in mem),None) or (G1.get(d['id']) if f in C.FR else None); z=Z.get((f,d['id']))
            if q and z and all(m in q for m in X.MEM): S[d['site']].append((math.log(z),[F([q[m] for m in X.MEM])]+[q[m] for m in X.MEM]))
        L=list(S.values())
        def slope(L,j,truth=False):
            v=[(z,e[j],1/len(s)) for s in L for z,e in s]; w=sum(c for *_,c in v); mz=sum(z*c for z,_,c in v)/w; me=sum(e*c for _,e,c in v)/w; vz=sum((z-mz)**2*c for z,_,c in v)/w; ve=sum((e-me)**2*c for _,e,c in v)/w; cze=sum((z-mz)*(e-me)*c for z,e,c in v)/w; return (ve+cze)/(vz+ve+2*cze),ve/(vz+ve),cze/vz,math.sqrt(vz),math.sqrt(ve)
        a=slope(L,0); b=sorted(slope([L[G.randrange(len(L))] for _ in L],0)[0] for _ in range(300)); one=[slope(L,j)[0] for j in range(1,5)]; R['ens'].append(a[0]); R['noise'].append(a[1]); R['one'].append(F(one))
        print('%-10s sites %3d spread of truth %.2f, of error %.2f | ensemble: error on own answer %+.2f [%+.2f, %+.2f], if pure added noise %+.2f; error on truth %+.2f | single members, on own answer: mean %+.2f'%(f,len(L),a[3],a[4],a[0],b[7],b[292],a[1],a[2],F(one)))
    print({k:'%.2f'%F(v) for k,v in R.items()})
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
