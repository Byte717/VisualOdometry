"""(1) What a perfect fix of each shared part is worth to the ensemble (rms). (2) Is the ensemble's leftover error readable from cheap per-photo numbers of the photo itself (predicted distance, gap between lines)? leave-one-set-out line fit after removing set means. (3) upper bound on the part no photo reader can remove, per set."""
import math, random, statistics as st, sys, itertools
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x6_place as P, x5_c1b as Q, x4_shared as X
F=st.fmean; G=random.Random(2)
M=('metricanything_pointmap','foundationgeo','moge2'); U=('unidepth_v2','unik3d')
def main(argc,*argv):
    S=P.photos(); tot=[]
    print('set: rms of ensemble of the two lines; upper bound (rms) on what no reader of the photo can remove, about the set means; place-tied part of it')
    for ds in S:
        L=[[(F([r[m] for m in M]),F([r[m] for m in U])) for r in s] for s in S[ds].values()]; al=[x for s in L for x in s]; w=[1/len(s)/len(L) for s in L for _ in s]
        ma=sum(a*q for (a,_),q in zip(al,w)); mb=sum(b*q for (_,b),q in zip(al,w)); sp=sum((a-ma)*(b-mb)*q for (a,b),q in zip(al,w)); en=math.sqrt(sum(((a+b)/2)**2*q for (a,b),q in zip(al,w))); enc=math.sqrt(sum(((a+b-ma-mb)/2)**2*q for (a,b),q in zip(al,w)))
        Y=[]
        for _ in range(200):
            z=[[(a-ma,b-mb) for a,b in L[G.randrange(len(L))]] for _ in L]; Y.append(F([F([a*b for a,b in s]) for s in z]))
        Y.sort(); r=lambda x:math.sqrt(max(0,x)); print('%-10s photos %4d ensemble rms %.3f, about its set mean %.3f | bound %.3f [%.3f, %.3f] | share of the ensemble\'s squared spread %.2f'%(ds,len(al),en,enc,r(sp),r(Y[5]),r(Y[194]),sp/enc**2)); tot.append((en,enc,r(sp)))
    print('mean over sets: %.3f %.3f %.3f'%tuple(F(c) for c in zip(*tot)))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
