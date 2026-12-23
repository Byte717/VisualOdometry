"""Where the ensemble's size error lives. Exposed sets, dev half; Gate 1 sets, spent. Ensemble e = mean of the four members' e. Families equal, sites equal within a family, photos equal within a site."""
import gzip, json, math, random, re, statistics as st, sys, tarfile
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x4_shared as X
F=st.fmean; B=X.B
OUT={'courtyard','electro','facade','meadow','playground'}
def dimed():
    keep=X.load(); z=defaultdict(list); t=tarfile.open(B+'results/r4_C1/dimed_ensemble.tgz')
    for m in X.MEM:
        for ds in X.SETS:
            for l in t.extractfile(f'results/main/{m}/{ds}.jsonl'):
                f=re.search(rb'"filename":\s*"([^"]+)"',l).group(1).decode(); g=X.group(ds,f)
                if ds=='ETH3D' and X.locked(g): continue
                if (ds,g,f) in keep:
                    d=json.loads(l)['depth_metric']; d['rel']>.02 and z[ds,g,f].append(d['sq_rel']/d['rel']**2)
    R=[]
    for k,v in keep.items():
        ds,g,f=k; kind={'KITTI':'driving','DDAD':'driving','HAMMER':'table top','NYUv2':'room','iBims-1':'room'}.get(ds) or ('outdoor on foot' if (ds=='ETH3D' and g in OUT) or (ds=='DIODE' and 'outdoor' in f) else 'room')
        R.append(dict(fam=ds,site=g,e=F([v[m] for m in X.MEM]),m=[v[m] for m in X.MEM],z=st.median(z[k]) if z[k] else None,kind=kind))
    return R
def gate():
    D=defaultdict(dict)
    for f in('zedd','rellis','fiord'):
        for l in gzip.open(B+'experiments/R2/gate1_records/'+f+'.jsonl.gz','rt'):
            r=json.loads(l); D[r['family'],r['scene'],r['id']][r['arm']]=r
    R=[]
    for (f,s,i),a in D.items():
        if all(m+'/U' in a for m in X.MEM):
            R.append(dict(fam=f,site=s,e=F([a[m+'/U']['e_med'] for m in X.MEM]),m=[a[m+'/U']['e_med'] for m in X.MEM],ek=a['ensemble/K']['e_med'],eu=a['ensemble/U']['e_med'],z=math.exp(a['ensemble/U']['lz']),kind={'RELLIS-3D':'outdoor on foot'}.get(f,f)))
    return R
def weigh(R):
    fam=sorted({r['fam'] for r in R}); S=defaultdict(list); [S[r['fam'],r['site']].append(r) for r in R]; n={f:sum(k[0]==f for k in S) for f in fam}
    for k,v in S.items():
        for r in v: r['w']=1/len(fam)/n[k[0]]/len(v)
    return S,fam
def med(v):   # weighted median
    v=sorted(v); t=sum(w for _,w in v)/2; c=0
    for x,w in v:
        c+=w
        if c>=t: return x
def top(p,share):
    p=sorted(p,reverse=True); T=sum(e*w for e,w in p); W=sum(w for _,w in p); c=o=0
    for e,w in p:
        if c+w>=share*W: return (o+e*(share*W-c))/T
        c+=w; o+=e*w
def main(argc,*argv):
    for name,R in(('SEVEN EXPOSED SETS, dev half',dimed()),('GATE 1 SETS, spent',gate())):
        S,fam=weigh(R); M=sum(abs(r['e'])*r['w'] for r in R); print('\n==',name,len(R),'photos',len(S),'sites; macro |e| %.4f'%M)
        for f in fam:
            q=[r for r in R if r['fam']==f]; W=sum(r['w'] for r in q); print('  %-10s %4d sites %4d photos |e| %.3f bias %+.3f share of error %.2f'%(f,sum(k[0]==f for k in S),len(q),sum(abs(r['e'])*r['w'] for r in q)/W,sum(r['e']*r['w'] for r in q)/W,sum(abs(r['e'])*r['w'] for r in q)/M))
        P=[(abs(r['e']),r['w']) for r in R]; print('  worst photos hold: '+', '.join('%d%% -> %.0f%%'%(100*s,100*top(P,s)) for s in(.05,.1,.2,.5)),'(half-normal: 5% -> 15%, 10% -> 26%, 20% -> 44%, 50% -> 80%)')
        Q=[(F([abs(r['e']) for r in v]),sum(r['w'] for r in v)) for v in S.values()]; print('  worst sites hold:  '+', '.join('%d%% -> %.0f%%'%(100*s,100*top(Q,s)) for s in(.05,.1,.2,.5)))
        g=lambda q:100*(1-sum(abs(q(r))*r['w'] for r in R)/M)
        c=med([(r['e'],r['w']) for r in R]); fc={f:med([(r['e'],r['w']) for r in R if r['fam']==f]) for f in fam}; sc={k:med([(r['e'],1) for r in v]) for k,v in S.items()}
        print('  ORACLES: one constant %.1f%%; one constant per family %.1f%%; one per site %.1f%%; best of four members %.1f%%; median of members %.1f%%; sign fixed (|e| of half) %.1f%%'%(g(lambda r:r['e']-c),g(lambda r:r['e']-fc[r['fam']]),g(lambda r:r['e']-sc[r['fam'],r['site']]),g(lambda r:min(r['m'],key=abs)),g(lambda r:st.median(r['m'])),50))
        if 'ek' in R[0]:
            a=sum(abs(r['eu'])*r['w'] for r in R); b=sum(abs(r['ek'])*r['w'] for r in R); print('  true focal: %.4f -> %.4f = %.1f%%'%(a,b,100*(1-b/a)),{f:'%.3f->%.3f'%(sum(abs(r['eu'])*r['w'] for r in R if r['fam']==f)*len(fam),sum(abs(r['ek'])*r['w'] for r in R if r['fam']==f)*len(fam)) for f in fam})
        for lab,key in(('kind',lambda r:r['kind']),('distance',lambda r:None if not r['z'] else next(n for n,u in(('0 <1.5 m',1.5),('1 1.5-3 m',3),('2 3-6 m',6),('3 6-12 m',12),('4 >12 m',1e9)) if r['z']<u))):
            G=defaultdict(list); [G[key(r)].append(r) for r in R]
            for k in sorted(G,key=str):
                q=G[k]; W=sum(r['w'] for r in q); A=sum(abs(r['e'])*r['w'] for r in q); allsame=sum(r['w'] for r in q if len({x>0 for x in r['m']})==1)/W
                print('   %-9s %-16s sites %3d weight %.2f |e| %.3f bias %+.3f share %.2f | solved as a corrector %4.1f%%, halved %4.1f%% | perfect fifth member there %4.1f%% | all four same side %.2f'%(lab,k,len({(r['fam'],r['site']) for r in q}),W,A/W,sum(r['e']*r['w'] for r in q)/W,A/M,100*A/M,50*A/M,20*A/M,allsame))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
