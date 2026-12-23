import gzip, json, math, random, re, statistics as st, sys, tarfile
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_c1 as C, x4_shared as X
F=st.fmean; wm=C.wm; wc=C.wc
HOME=['ARKitScenes','Argoverse2','Hypersim','MetricScenes','PanoInfinigen','TartanAirV2']
def home(f):
    v=[d for d in C.load(f,True) if d['role']=='gate']; S=defaultdict(list); [S[d['site']].append(d) for d in v]
    for s in S.values():
        for d in s: d['w']=1/len(S)/len(s)
    return v
def W(D,fs):
    n=m=0
    for f in fs:
        v=D[f]; w=[d['w'] for d in v]; x=[-d['old'] for d in v]; a=[d['a'] for d in v]; n+=wc(x,a,w); m+=wc(x,x,w)
    return n/m
def dist():
    z=defaultdict(list); t=tarfile.open(C.B+'results/r4_C1/dimed_ensemble.tgz')
    for m in X.MEM:
        for ds in C.SETS:
            for l in t.extractfile(f'results/main/{m}/{ds}.jsonl'):
                f=re.search(rb'"filename":\s*"([^"]+)"',l).group(1).decode()
                if ds=='ETH3D' and X.locked(f.split('/')[0]): continue
                d=json.loads(l)['depth_metric']; d['rel']>.02 and z[ds,f].append(d['sq_rel']/d['rel']**2)
    Z={k:st.median(v) for k,v in z.items()}
    for f,n in (('zedd','ZEDD'),('rellis','RELLIS-3D'),('fiord','FIORD')):
        for l in gzip.open(C.B+f'experiments/R2/gate1_records/{f}.jsonl.gz','rt'):
            r=json.loads(l)
            if r['arm']=='ensemble/U': Z[n,r['id']]=math.exp(r['lz'])
    return Z
def main(argc,*argv):
    H={f:home(f) for f in HOME}; D={f:C.load(f) for f in C.SETS+C.FR}; Z=dist()
    print('W per family, needed sd'); 
    for nm,Q in (('home',H),('away',D)):
        for f,v in Q.items(): print('  %-5s %-14s W %+.2f needed sd %.3f'%(nm,f,W(Q,[f]),math.sqrt(wc([d['old'] for d in v],[d['old'] for d in v],[d['w'] for d in v]))))
    kn=['ARKitScenes','Argoverse2','Hypersim']; nw=['MetricScenes','PanoInfinigen','TartanAirV2']; aw=[f for f in C.SETS if f!='HAMMER']
    G=random.Random(0)
    def boot(Q,fs,n=400):
        o=[]
        for _ in range(n):
            P={}
            for f in fs:
                S=defaultdict(list); [S[d['site']].append(d) for d in Q[f]]; k=list(S); P[f]=[d for s in G.choices(k,k=len(k)) for d in S[s]]
            o.append(W(P,fs))
        o.sort(); return '[%.2f, %.2f]'%(o[int(.025*n)],o[int(.975*n)])
    for nm,Q,fs in (('home, pooled',H,HOME),('home, three families MoGe-2 is good at',H,kn),('home, three with large errors',H,nw),('away, seven sets',D,C.SETS),('away, without HAMMER',D,aw),('away, HAMMER only',D,['HAMMER']),('three Gate 1 sets',D,C.FR),('ZEDD',D,['ZEDD'])): print('  %-42s W %.2f %s'%(nm,W(Q,fs),boot(Q,fs)))
    print('gain by distance (median depth of the photo), all ten sets; photos equal within a bin and set, sets equal')
    miss=0
    for lo,hi in ((0,1),(1,1.5),(1.5,3),(3,6),(6,12),(12,999)):
        rows=[]
        for f,v in D.items():
            q=[d for d in v if (z:=Z.get((f,d['id']))) and lo<=z<hi]
            if len(q)>=8: rows.append((f,len(q),F([abs(d['old']) for d in q]),F([F(map(abs,d['new'])) for d in q]),F([d['old'] for d in q]),F([d['a'] for d in q]),st.pstdev([d['a'] for d in q])))
        print('  %5.1f to %5.1f m: '%(lo,hi)+'; '.join('%s n%d %.3f->%.3f (needs %+.2f gets %+.2f sd %.2f)'%(f,n,a,b,-m,s,t) for f,n,a,b,m,s,t in rows))
    print('ids without a distance:',{f:sum((f,d['id']) not in Z for d in v) for f,v in D.items()})
    # ZEDD: how much of the size spread does C1 remove; bias fixed
    K={}
    for l in gzip.open(C.B+'experiments/R2/gate1_records/zedd.jsonl.gz','rt'):
        r=json.loads(l)
        if r['arm']=='moge2/K': K[r['id']]=r['e_med']
    v=D['ZEDD']; k=[K[d['id']] for d in v]; a=[d['a'] for d in v]; print('ZEDD, true focal: sd of size error %.3f -> %.3f; |size error| about its own median %.3f -> %.3f'%(st.pstdev(k),st.pstdev([x+y for x,y in zip(k,a)]),F([abs(x-st.median(k)) for x in k]),F([abs(x+y-st.median([p+q for p,q in zip(k,a)])) for x,y in zip(k,a)])))
    o=[]
    for _ in range(2000):
        i=[G.randrange(len(k)) for _ in k]; o.append(1-st.pstdev([k[j]+a[j] for j in i])/st.pstdev([k[j] for j in i]))
    o.sort(); print('  cut of the spread, interval %.0f%% to %.0f%%'%(100*o[50],100*o[1949]))
    big=sorted(zip([abs(x) for x in k],k,a),reverse=True)[:8]; print('  largest size errors (error, applied):',['%+.2f %+.2f'%(x,y) for _,x,y in big])
    print('indoor sets, mean needed and applied:',{f:('%+.3f'%-wm([d['old'] for d in v],[d['w'] for d in v]),'%+.3f'%wm([d['a'] for d in v],[d['w'] for d in v])) for f,v in {**{x:H[x] for x in('ARKitScenes','Hypersim','PanoInfinigen')},**{x:D[x] for x in('NYUv2','iBims-1','HAMMER','FIORD','ETH3D')}}.items()})
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
