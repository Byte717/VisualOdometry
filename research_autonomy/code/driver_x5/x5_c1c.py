import math, random, statistics as st, sys
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_c1 as C, x5_c1b as Q
F=st.fmean; G=random.Random(1)
def within(v,key):
    S=defaultdict(list); [S[d['site']].append(d) for d in v]; o=[]
    for s in S.values():
        if len(s)>=3: x=[key(d) for d in s]; m=F(x); o.append(sum((a-m)**2 for a in x)/(len(x)-1))
    return o
def sim(c,bias,sets,T,q_lo,q_left,tau=0.,sd=.15):
    """uncentred shared share c of a member's squared site error; share `bias` of the shared part is one constant per set; tau = truth scale error per site, in ln"""
    P=H1=H2=R=0
    for _ in range(T):
        ok1=ok2=True; ref=False
        for n,blk in sets:
            B=math.sqrt(c*bias)*sd; s1=math.sqrt(c*(1-bias))*sd; own=math.sqrt(1-c)*sd; bl=defaultdict(lambda:[0,0]); u=0
            for i in range(n):
                if i%blk==0: u=G.gauss(0,1)
                s=B+s1*(math.sqrt(.5)*u+math.sqrt(.5)*G.gauss(0,1) if blk>1 else u)+G.gauss(0,tau); x=[s+G.gauss(0,own) for _ in range(4)]; q=sum(y*y for y in x); b=bl[i//blk]; b[0]+=(sum(x)**2-q)/12; b[1]+=q/4
            bl=list(bl.values()); cs=[]
            for _ in range(200):
                p=q=0
                for _ in bl: a,b=bl[int(G.random()*len(bl))]; p+=a; q+=b
                cs.append(max(0,p/q))
            cs.sort(); lo,hi=cs[5],cs[194]; left=1-math.sqrt(lo/((1+3*lo)/4)) if lo>0 else 1; ok1&=lo>=q_lo; ok2&=left<=q_left; ref|=hi<q_lo
        P+=ok1 and ok2; H1+=ok1; H2+=ok2; R+=ref
    return H1/T,H2/T,P/T,R/T
def main(argc,*argv):
    print('photo-within-site sd of the error, MoGe-2 -> C1, sites with 3+ photos')
    A=[('home '+f,Q.home(f)) for f in Q.HOME]+[('away '+f,C.load(f)) for f in ('KITTI','ETH3D','DIODE','HAMMER','RELLIS-3D','FIORD')]
    for n,v in A:
        a=within(v,lambda d:d['old']); b=within(v,lambda d:d['old']+d['a']); c=lambda i:1-math.sqrt(F([b[j] for j in i])/F([a[j] for j in i])); o=sorted(c([G.randrange(len(a)) for _ in a]) for _ in range(1000)); print('  %-20s sites %3d %.3f -> %.3f cut %.0f%% [%.0f, %.0f]'%(n,len(a),math.sqrt(F(a)),math.sqrt(F(b)),100*c(range(len(a))),100*o[25],100*o[974]))
    k=['NYUv2','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; D={f:C.load(f) for f in C.SETS}; m=lambda f,g:C.wm([g(d) for d in D[f]],[d['w'] for d in D[f]])
    for nm,fs in (('seven',C.SETS),('without KITTI',k)): x=[m(f,lambda d:-d['old']) for f in fs]; y=[m(f,lambda d:d['a']) for f in fs]; print('F',nm,'%.2f'%st.linear_regression(x,y).slope)
    print('claim 1, units: Wanderland 121 or 70 groups; trucks 78 non-motorway places, 252 motorway places in blocks of 3')
    for lab,sets in (('W121 + other78',((121,1),(78,1))),('W70 + other78',((70,1),(78,1))),('W70 only',((70,1),)),('motorway only',((252,3),))):
        for c in (.10,.20,.30,.38,.56):
            print('  %-16s true share %.2f, gain left %2.0f%% | lower bound >=.15: %.2f | gain left upper <=35%%: %.2f | both %.2f | upper bound <.15 somewhere %.2f'%(lab,c,100*(1-math.sqrt(c/((1+3*c)/4))),*sim(c,.3,sets,150,.15,.35)))
    print('truth error tau per place adds tau^2 to the shared part. Member sd .10 (trucks) and .15 (Wanderland): apparent share when the true share is 0, and allowed tau if it may add .03')
    for sd in (.05,.08,.10,.15): print('  sd %.2f:'%sd,{t:'%.2f'%(t*t/(sd*sd+t*t)) for t in (.01,.02,.03,.05)},'tau for .03: %.3f, for .05: %.3f'%(sd*math.sqrt(.03/.97),sd*math.sqrt(.05/.95)))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
