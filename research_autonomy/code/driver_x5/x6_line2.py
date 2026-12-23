"""Line-based mark: c_L = mean product of the two line averages / their mean square. Power by resampling real places; curve by number of lines."""
import math, random, statistics as st, sys
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_claim as Q
F=st.fmean; G=random.Random(6); M=['metricanything_pointmap','foundationgeo','moge2']; U=['unidepth_v2','unik3d']
def red(v): return F([v[m] for m in M]),F([v[m] for m in U])
def c(V): return F([a*b for a,b in V])/(F([a*a+b*b for a,b in V])/2)
def lo_hi(V,n=150):
    o=sorted(c([V[int(G.random()*len(V))] for _ in V]) for _ in range(n)); return o[int(.025*n)],o[int(.975*n)-1]
def main(argc,*argv):
    T=Q.table(); P={f:[red(v) for v in T[f].values()] for f in T}
    foot=[x for f in P if f not in('NYUv2','KITTI','DDAD') for x in P[f]]; drive=P['KITTI']+P['DDAD']
    r=lambda V:math.sqrt(F([x*x for x in V]))
    for n,V in (('foot',foot),('driving',drive),('NYUv2',P['NYUv2'])):
        one=(r([a for a,_ in V])+r([b for _,b in V]))/2; two=r([(a+b)/2 for a,b in V]); print(n,len(V),'c_L %.2f'%c(V),'one line %.3f two lines %.3f gain %.1f%%, promise %.1f%%; same side %.2f'%(one,two,100*(1-two/one),100*(1-math.sqrt(F([a*a+b*b for a,b in V]))/2/one),F([a*b>0 for a,b in V])))
    for h in (0,.3,1):
        for lab,Z,ns in (('foot',foot,(70,85,121)),('driving',drive,(78,))):
            fl=lambda V:[(a,b*(-1 if G.random()<h/2 else 1)) for a,b in V]
            for n in ns:
                o=[lo_hi(fl([Z[int(G.random()*len(Z))] for _ in range(n)])) for _ in range(100)]; print('mix %.1f true c %.2f %s n %d: lower >= .15 %.2f, lower >= .10 %.2f, lower > 0 %.2f, upper < .15 %.2f'%(h,c(fl(Z*4)),lab,n,F([a>=.15 for a,_ in o]),F([a>=.10 for a,_ in o]),F([a>0 for a,_ in o]),F([b<.15 for _,b in o])))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
