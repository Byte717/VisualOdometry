"""Where does the shared size error sit: in the place, or in the view? Exposed records, all photos of sites with 2+ photos.
two lines: M = mean(MetricAnything, FoundationGeo, MoGe-2), U = mean(UniDepthV2, UniK3D).
SP = mean e_M(i) e_U(i): same photo, other line. OP = mean e_M(i) e_U(j), i != j, same place: tied to the place or the set. SW = product of the set means of the lines.
Also a leave-one-out place constant for the ensemble."""
import math, random, statistics as st, sys, tarfile, re, json
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x4_shared as X, x5_c1 as C
F=st.fmean; G=random.Random(7)
def photos():
    E=defaultdict(dict); t=tarfile.open(X.B+'results/r4_C1/dimed_ensemble.tgz')
    for m in X.MEM:
        for ds in X.SETS:
            for l in t.extractfile(f'results/main/{m}/{ds}.jsonl'):
                f=re.search(rb'"filename":\s*"([^"]+)"',l).group(1).decode()
                if ds=='ETH3D' and X.locked(X.group(ds,f)): continue
                s=json.loads(l)['metric_scale']
                if s and s>0: E[ds,f][m]=-math.log(s)
    S=defaultdict(lambda: defaultdict(list))
    for ds in X.SETS:
        for d in C.load(ds):
            v=next((E[ds,a] for a in (d['id'],d['id'].replace('__','/'),d['id']+'.png',d['id'].rsplit('.',1)[0]) if (ds,a) in E),None)
            if v and len(v)==4: S[ds][d['site']].append({**v,'moge2':d['old']})
    for (f,sc,i),v in X.gate().items():
        if len(v)==5: S[f][sc].append(v)
    return S
def parts(L):
    sp=F([F([a*b for a,b in s]) for s in L]); op=F([(sum(a for a,_ in s)*sum(b for _,b in s)-sum(a*b for a,b in s))/(len(s)*(len(s)-1)) for s in L]); ma=F([F([a for a,_ in s]) for s in L]); mb=F([F([b for _,b in s]) for s in L]); own=F([F([(a*a+b*b)/2 for a,b in s]) for s in L]); return sp,op,ma*mb,own
def main(argc,*argv):
    S=photos(); R={}
    print("shares of one line's squared error: not shared | shared, this view only | shared, place | shared, whole set")
    for ds in S:
        L=[[(F([r[m] for m in ('metricanything_pointmap','foundationgeo','moge2')]),F([r[m] for m in('unidepth_v2','unik3d')])) for r in s] for s in S[ds].values() if len(s)>1]; n1=sum(len(s)==1 for s in S[ds].values())
        if len(L)<4: print('%-10s sites with 2+ photos: %d'%(ds,len(L))); continue
        sp,op,sw,own=parts(L); B=[]
        for _ in range(300):
            a,b,c,o=parts([L[G.randrange(len(L))] for _ in L]); B.append((1-a/o,(a-b)/o,(b-c)/o,c/o))
        ci=lambda k:'[%.2f, %.2f]'%tuple(sorted(x[k] for x in B)[j] for j in(7,292)); R[ds]=(1-sp/own,(sp-op)/own,(op-sw)/own,sw/own)
        print('%-10s sites %3d (+%d with one photo), line rms %.3f: '%(ds,len(L),n1,math.sqrt(own)),' | '.join('%+.2f %s'%(x,ci(k)) for k,x in enumerate(R[ds])))
        e=[[F([r[m] for m in X.MEM]) for r in s] for s in S[ds].values() if len(s)>1]; base=F([F(map(abs,s)) for s in e]); loo=F([F([abs(x-(sum(s)-x)/(len(s)-1)) for x in s]) for s in e]); mu=F([F(s) for s in e]); sett=F([F([abs(x-mu) for x in s]) for s in e]); own1=F([F([abs(x-F(s)) for x in s]) for s in e]); print('             ensemble |e| %.3f | constant from the OTHER photos of the place %.3f (%+.0f%%) | own place mean %.3f (%+.0f%%) | set mean %.3f (%+.0f%%)'%(base,loo,100*(1-loo/base),own1,100*(1-own1/base),sett,100*(1-sett/base)))
    print('mean over sets', ' | '.join('%.2f'%F(c) for c in zip(*R.values())))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
