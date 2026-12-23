import itertools, statistics as st, sys, math, random
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x5_where as W, x4_shared as X
F=st.fmean
def cov(a,b): ma,mb=F(a),F(b); return F([(x-ma)*(y-mb) for x,y in zip(a,b)])
def main(argc,*argv):
    for nm,R in (('dev half',W.dimed()),('Gate 1',W.gate())):
        S,fam=W.weigh(R); print('==',nm,'shared share of member variance: between sites / within sites (families with >=5 photos per site)')
        for f in fam:
            s=[v for k,v in S.items() if k[0]==f]
            if min(len(s),F([len(v) for v in s]))<4: continue
            mm=[[F([r['m'][m] for r in v]) for v in s] for m in range(4)]; own=F([cov(x,x) for x in mm]); sh=F([cov(a,b) for a,b in itertools.combinations(mm,2)])
            ww=[[r['m'][m]-F([q['m'][m] for q in v]) for v in s for r in v] for m in range(4)]; o2=F([cov(x,x) for x in ww]); s2=F([cov(a,b) for a,b in itertools.combinations(ww,2)])
            print('  %-10s sites %2d: between sites sd %.3f shared %.2f | photo within site sd %.3f shared %.2f'%(f,len(s),math.sqrt(own),sh/own,math.sqrt(o2),s2/o2))
    # sister photo part: what a fifth member gains if its photo part shrinks
    print('fifth member (pair corr .55 at the start, spread as a member) whose photo part (share h of its variance, half of it shared) is cut by c')
    m=.55; 
    for h in (.3,.5):
        for c in (0,.5,1.):
            # member e = site part (var 1-h) + photo part (var h); shared share .55 in both; ensemble mean of 4
            ens=(1+3*m)/4; 
            # new member photo part scaled by (1-c)
            v5=(1-h)+h*(1-c)**2; cv=m*((1-h)+h*(1-c)); tot=(16*ens+v5+8*cv)/25; print('   h %.1f c %.1f gain %.1f%%'%(h,c,100*(1-math.sqrt(tot/ens))))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
