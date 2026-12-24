"""Claim 1 rehearsal on exposed records: site means of ln error for five models; curve of the average over 1..5 models; marks; power by resampling real places (heavy tails kept)."""
import itertools, math, random, statistics as st, sys
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x4_shared as X, x5_c1 as C
F=st.fmean; M5=X.MEM+['moge2']; G=random.Random(3)
def table():
    T=defaultdict(dict); E=X.load(); old={}
    for f in C.SETS:
        for d in C.load(f): old[f,d['id']]=d['old']
    miss=0; S=defaultdict(list)
    for (ds,g,f),v in E.items():
        o=next((old[ds,a] for a in (f,f.replace('__','/'),f+'.png',f.rsplit('.',1)[0]) if (ds,a) in old),None)
        if o is None: miss+=1; continue
        S[ds,g].append({**v,'moge2':o})
    for k,v in X.gate().items():
        if len(v)==5: S[k[0],k[1]].append(v)
    for k,v in S.items(): T[k[0]][k[1]]={m:F([r[m] for r in v]) for m in M5}
    print('photos without a MoGe-2 record:',miss); return T
SUB={k:list(itertools.combinations(M5,k)) for k in range(1,6)}
def stats(V):
    """V list of dict model->site error. returns c (uncentred shared share, 4 members), left (gain left, rms), mae curve, gain 4->5 averaged over the five choices, same if independent (rms), rms gain 4->5"""
    own=F([v[m]**2 for v in V for m in X.MEM]); cr=F([v[a]*v[b] for v in V for a,b in itertools.combinations(X.MEM,2)]); c=cr/own
    left=1-math.sqrt(max(0,c)/((1+3*c)/4)) if c>0 else 1
    mae={k:F([F([abs(F([v[m] for m in s])) for v in V]) for s in SUB[k]]) for k in (1,4,5)}
    r=lambda s:math.sqrt(F([F([v[m] for m in s])**2 for v in V])); r4=F([r(s) for s in SUB[4]]); r5=r(M5); ms={m:F([v[m]**2 for v in V]) for m in M5}
    i4=F([math.sqrt(sum(ms[m] for m in s))/4 for s in SUB[4]]); i5=math.sqrt(sum(ms.values()))/5
    # cross-model fold: gain of 1->4 and share of independent
    return dict(c=c,left=left,g14=1-mae[4]/mae[1],g45=1-mae[5]/mae[4],g45r=1-r5/r4,ind=1-i5/i4)
def ci(V,n=300,blk=None):
    o=[stats([V[int(G.random()*len(V))] for _ in V]) for _ in range(n)]; return {k:(sorted(x[k] for x in o)[int(.025*n)],sorted(x[k] for x in o)[int(.975*n)]) for k in o[0]}
def main(argc,*argv):
    T=table()
    for f in T:
        V=list(T[f].values())
        if len(V)<5: print(f,len(V),'places: too few'); continue
        s=stats(V); b=ci(V); print('%-9s places %3d'%(f,len(V)),' '.join('%s %.2f [%.2f,%.2f]'%(k,s[k],*b[k]) for k in s),'member rms',' '.join('%.3f'%math.sqrt(F([v[m]**2 for v in V])) for m in M5))
    out=[v for f in ('KITTI','DIODE','DDAD','rellis','RELLIS-3D') if f in T for v in T[f].values()]; ho=[v for f in ('ETH3D','iBims-1','NYUv2','zedd','ZEDD') if f in T for v in T[f].values()]
    nyu=[v for v in T['NYUv2'].values()]; foot=[v for f in T if f not in('NYUv2','KITTI','DDAD') for v in T[f].values()]
    print('pools: driving/outdoor',len(out),'home/foot without NYUv2',len(foot))
    for lab,P,ns in (('driving pool KITTI+DDAD',[v for f in('KITTI','DDAD') for v in T[f].values()],(78,121,252)),('foot pool (no NYUv2, KITTI, DDAD)',foot,(70,121))):
        t=stats(P); print(lab,len(P),{k:'%.2f'%x for k,x in t.items()})
        for n in ns:
            R=defaultdict(list)
            for _ in range(60):
                V=[P[int(G.random()*len(P))] for _ in range(n)]; b=ci(V,150)
                for k in b: R[k].append(b[k])
            print('   n %3d: lower bound of c >= .15 in %.2f, >= .20 in %.2f | upper bound of left <= .35 in %.2f | upper g45 <= .05 in %.2f, <= .053 (half of independent) %.2f | half-widths c %.2f, g45 %.3f, g14 %.3f'%(n,F([x[0]>=.15 for x in R['c']]),F([x[0]>=.2 for x in R['c']]),F([x[1]<=.35 for x in R['left']]),F([x[1]<=.05 for x in R['g45']]),F([x[1]<=.053 for x in R['g45r']]),F([(x[1]-x[0])/2 for x in R['c']]),F([(x[1]-x[0])/2 for x in R['g45']]),F([(x[1]-x[0])/2 for x in R['g14']])))
        # truth error added: common error per place
        for tau in (.01,.02,.03,.05):
            ind=[]; 
            for _ in range(20):
                V=[]
                for v in P: d=G.gauss(0,tau); V.append({m:x+d for m,x in v.items()})
                s=stats(V); ind.append((s['c'],s['g45']))
            print('   truth error %.2f per place: c %.2f, g45 %.3f'%(tau,F([a for a,_ in ind]),F([a for _,a in ind])))
        # a world without shared error: random signs per model and place, same sizes
        z=[stats([{m:x*(1 if G.random()<.5 else -1) for m,x in v.items()} for v in P]) for _ in range(20)]; print('   same sizes, signs made independent: c %.2f, g14 %.2f, g45 %.3f (rms %.3f)'%tuple(F([q[k] for q in z]) for k in('c','g14','g45','g45r')))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
