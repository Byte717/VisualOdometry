"""Marks of claim 1 on exposed data and by resampling: c' lower >= .15; share of the independence gain realised by the fifth model, upper <= .5; g14 lower > 0 and point >= .10"""
import random, statistics as st, sys, math
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_claim as Q
F=st.fmean; G=random.Random(9)
def run(V,n=200,tau=0.):
    s=Q.stats(V); o=[]
    for _ in range(n):
        W=[V[int(G.random()*len(V))] for _ in V]; q=Q.stats(W); own=F([v[m]**2 for v in W for m in Q.X.MEM]); o.append((q['c']-tau*tau/own,q['g45r']/q['ind'],q['g14']))
    lo=lambda i:sorted(x[i] for x in o)[int(.025*n)]; hi=lambda i:sorted(x[i] for x in o)[int(.975*n)-1]
    return dict(A1=lo(0)>=.15,A2=hi(1)<=.5,A3=lo(2)>0 and s['g14']>=.10,ref=hi(0)<.15 or lo(1)>.5),(s['c'],lo(0),hi(0),s['g45r']/s['ind'],lo(1),hi(1),s['g14'],lo(2))
def mixw(v,h):
    """make a share of the shared part vanish: per place, model signs flipped with chance h/2"""
    return {m:x*(-1 if G.random()<h/2 else 1) for m,x in v.items()}
def main(argc,*argv):
    T=Q.table()
    for f in ('NYUv2','iBims-1','DDAD','ZEDD','KITTI','RELLIS-3D','DIODE','ETH3D'): m,x=run(list(T[f].values())); print(f,len(T[f]),m,'c %.2f [%.2f,%.2f] realised %.2f [%.2f,%.2f] g14 %.2f (low %.2f)'%x)
    dr=[v for f in('KITTI','DDAD') for v in T[f].values()]; ft=[v for f in T if f not in('NYUv2','KITTI','DDAD') for v in T[f].values()]
    for h in (0,.3,.5,1):
        for nw,no in ((121,78),(85,78)):
            R=defaultdict(list)
            for _ in range(40):
                a=run([mixw(ft[int(G.random()*len(ft))],h) for _ in range(nw)],120,.02)[0]; b=run([mixw(dr[int(G.random()*len(dr))],h) for _ in range(no)],120,.02)[0]
                R['pass'].append(all(a[k] and b[k] for k in('A1','A2','A3'))); R['refuted'].append(a['ref'] or b['ref']); R['A2w'].append(a['A2']); R['A1w'].append(a['A1']); R['A2t'].append(b['A2']); R['A1t'].append(b['A1'])
            c1=Q.stats([mixw(v,h) for v in ft*5])['c']; c2=Q.stats([mixw(v,h) for v in dr*2])['c']; print('sign mixing %.1f: true share foot %.2f, driving %.2f | Wanderland %d, trucks other %d:'%(h,c1,c2,nw,no),{k:'%.2f'%F(v) for k,v in R.items()})
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
