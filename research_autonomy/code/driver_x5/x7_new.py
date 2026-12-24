"""New pair of lines (D48): MoGe-2 + MetricAnything against UniDepthV2 + UniK3D. (0) the constant .0407 rebuilt, by family. (1) offsets, c, place part, rank for all ten sets, no camera / true camera / lens part; how much of the gap between the offsets is lens. (2) protocol marks for roads and on foot, whole lens error, half, a quarter; ruler .01 .02 .03."""
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y, x7_truck as T
rng=np.random.default_rng(31)
def main(argc,*argv):
    S=defaultdict(lambda:defaultdict(list))
    for l in open(Z.B+'results/r4_C1/runs/b0/gate.jsonl'):
        r=json.loads(l)
        if r['role']=='stop' and r['v']==0: S[r['family']][r['scene']].append(-r['e_old'])
    def fit(F,b=False):
        x,w=[],[]
        for f in F:
            L=list(S[f].values()); L=[L[i] for i in rng.integers(len(L),size=len(L))] if b else L
            for v in L: x+=v; w+=[1/len(L)/len(v)]*len(v)
        o=np.argsort(x); c=np.cumsum(np.array(w)[o]); return np.array(x)[o][np.searchsorted(c,c[-1]/2)]
    REN=['CARLA','Hypersim','PanoInfinigen','TartanAirV2']; fam=sorted(S)
    print('0. constant',{f:(len(S[f]),round(float(fit([f])),3)) for f in fam})
    for lab,F in(('all',fam),('rendered',REN),('measured',[f for f in fam if f not in REN]),*(('without '+x,[f for f in fam if f!=x]) for x in fam)): print('   %-22s %+.4f [%+.3f, %+.3f]'%(lab,fit(F),*np.percentile([fit(F,True) for _ in range(500)],[2.5,97.5])))
    D=Y.load(); PL={}; IX={}
    print('1. set | places | offsets MoGe, Uni | c | c_place [95%] | rank | same with true camera | FoundationGeo offset')
    for f,(g,U,K) in D.items():
        IX[f]=[np.flatnonzero(g==j) for j in range(g.max()+1)]; two=lambda E:np.stack([E[:,[0,1]].mean(1),E[:,[3,4]].mean(1)],1); PL[f]=(two(U),two(K)); u,k=Y.places(g,PL[f][0]),Y.places(g,PL[f][1]); s=''
        for x in(u,k):
            a,b=x.T; t=Y.st(a,b); q=Y.ci(a,b) if len(a)>=10 else np.full((2,4),np.nan); s+=' | %+.3f %+.3f | %+.2f [%+.2f,%+.2f] | %+.2f [%+.2f,%+.2f] | %+.2f | rms %.3f %.3f place %.3f %.3f'%(a.mean(),b.mean(),t[0],*q[:,0],t[1],*q[:,1],t[2],np.sqrt((a*a).mean()),np.sqrt((b*b).mean()),a.std(),b.std())
        gu,gk=np.diff(u.mean(0))[0],np.diff(k.mean(0))[0]; print('  %-10s %3d'%(f,len(u)),s,'|| gap %+.3f -> %+.3f | FG %+.2f %+.2f'%(gu,gk,Y.places(g,U)[:,2].mean(),Y.places(g,K)[:,2].mean()))
    def run(FS,n,q,h,rep=100):
        o={}
        for f in FS:
            U,K=PL[f]; X=K+h*(U-K); m=np.mean([T.marks(*np.array([X[rng.choice(IX[f][j],size=min(q,len(IX[f][j])),replace=False)].mean(0) for j in rng.integers(len(IX[f]),size=n)]).T,(.01,.02,.03),200) for _ in range(rep)],0); o[f]=m
        return o
    print('2. marks: c, c_place, rank, spread, place spread | refuted | M1 M2 M3 at .02 | pass at .01 .02 .03')
    for lab,n,q,FS in(('roads, 78 places, one photo',78,1,('KITTI','DDAD','RELLIS-3D','FIORD')),('on foot, 121 places, three photos',121,3,('NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD','FIORD')),('on foot, 85 places',85,3,('NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD','FIORD'))):
        for h in(1,.5,.25):
            o=run(FS,n,q,h); print(' ',lab,'lens x%.2f'%h)
            for f,m in o.items(): print('    %-10s'%f,' '.join('%+.2f'%x for x in m[:3]),'%.3f %.3f'%tuple(m[3:5]),'| %.2f |'%m[5],' '.join('%.2f'%x for x in m[10:13]),'|',' '.join('%.2f'%m[i] for i in(9,13,17)))
            a=np.mean(list(o.values()),0); print('    mean refuted %.2f pass %.2f %.2f %.2f'%(a[5],a[9],a[13],a[17]))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
