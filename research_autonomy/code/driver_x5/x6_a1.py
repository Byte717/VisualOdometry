"""Power of the line-based mark for two bars, .10 (related) and .25 (even endless lines cannot halve one line's error). Indoor pool = NYUv2 dev half + iBims-1."""
import random, statistics as st, sys
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_claim as Q, x6_line2 as L
F=st.fmean; G=random.Random(8)
def main(argc,*argv):
    T=Q.table(); P={f:[L.red(v) for v in T[f].values()] for f in T}
    Z={'on foot':[x for f in P if f not in('NYUv2','KITTI','DDAD') for x in P[f]],'driving':P['KITTI']+P['DDAD'],'homes':P['NYUv2']+P['iBims-1']}
    for h in (0,.5,1):
        for lab,ns in (('on foot',(56,70,85,121)),('driving',(78,)),('homes',(70,120,150))):
            for n in ns:
                fl=lambda V:[(a,b*(-1 if G.random()<h/2 else 1)) for a,b in V]; o=[L.lo_hi(fl([Z[lab][int(G.random()*len(Z[lab]))] for _ in range(n)]),120)[0] for _ in range(100)]
                print('mix %.1f, true c %.2f, %-8s n %3d: lower bound >= .10 in %.2f, >= .25 in %.2f'%(h,L.c(fl(Z[lab]*4)),lab,n,F([a>=.10 for a in o]),F([a>=.25 for a in o])))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
