"""(1) The constant by family on C1's stop sites: rendered families have an exact ruler. (2) Claim 2 marks with an ordinary lens (lens part of MoGe-2 scaled by h), ruler t against the claim, constant itself off. (3) Claim 1 marks at ruler .01."""
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z, x7_why as Y, x7_cam as C, x7_truck as T
rng=np.random.default_rng(21); G=np.arange(-.3,.5,.002)
def main(argc,*argv):
    S=defaultdict(lambda:defaultdict(list))
    for l in open(Z.B+'results/r4_C1/runs/b0/gate.jsonl'):
        r=json.loads(l)
        if r['role']=='stop': S[r['family']][r['scene']].append(r['e_old'])
    REN=['CARLA','Hypersim','PanoInfinigen','TartanAirV2']; fam=sorted(S); cur=lambda L:np.mean([np.abs(np.array(v)[:,None]+G).mean(0) for v in L],0); P={f:[np.abs(np.array(v)[:,None]+G).mean(0) for v in S[f].values()] for f in fam}
    print('1. best constant per family',{f:(len(P[f]),round(float(G[np.mean(P[f],0).argmin()]),3)) for f in fam})
    for lab,F in(('all',fam),('rendered',[f for f in fam if f in REN]),('real',[f for f in fam if f not in REN]),*(('without '+x,[f for f in fam if f!=x]) for x in fam)):
        b=[G[np.mean([np.mean([P[f][i] for i in rng.integers(len(P[f]),size=len(P[f]))],0) for f in F],0).argmin()] for _ in range(400)]; print('   %-24s constant %+.3f [%+.3f, %+.3f]'%(lab,G[np.mean([np.mean(P[f],0) for f in F],0).argmin()],*np.percentile(b,[2.5,97.5])))
    D=Y.load(); IX={f:[np.flatnonzero(g==j) for j in range(g.max()+1)] for f,(g,_,_) in D.items()}
    print('2. claim 2. R1: gain >= 3%, lower > 0 with truth nearer by t; R2: MoGe-2 lens part upper bound <= -.02. columns: median gain % | R2 | R1 at t .01 .02 .03 | both at .02 | refuted (upper < 3% even with truth farther by .02) | R1 at .02 with constant .02, .06')
    for lab,n,q,FS in(('roads, 78 places, one photo',78,1,('KITTI','DDAD','RELLIS-3D','FIORD')),('on foot, 121 places, three photos',121,3,('NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD','FIORD'))):
        for h in(1,.5,.25):
            A=[]
            for f in FS:
                _,U,K=D[f]; X=np.stack([K[:,0]+h*(U[:,0]-K[:,0]),h*(U[:,0]-K[:,0])],1); r=[]
                for _ in range(120):
                    x=np.array([X[rng.choice(IX[f][j],size=min(q,len(IX[f][j])),replace=False)].mean(0) for j in rng.integers(len(IX[f]),size=n)]); u,l=x.T; W=C.bt(n,250); g=lambda t,k:C.ci(np.abs(u+t+k),np.abs(u+t),W); ok=lambda c:c[0]>=.03 and c[1]>0
                    r2=np.percentile((W@l)[1:],97.5)<=-.02; v=[ok(g(t,.0407)) for t in(.01,.02,.03)]; r.append([100*g(0,.0407)[0],r2,*v,r2 and v[1],g(-.02,.0407)[2]<.03,ok(g(.02,.02)),ok(g(.02,.06))])
                A.append(np.r_[np.median([y[0] for y in r]),np.mean([y[1:] for y in r],0)])
            print(' ',lab,'lens x%.2f'%h,'| '.join('%s %+.0f'%(f,a[0])+' '+' '.join('%.2f'%y for y in a[1:]) for f,a in zip(FS,A))); print('      mean',np.round(np.mean(A,0),2))
    print('3. claim 1 all marks at ruler .01 / .02 / .03')
    PP={f:(np.stack([U[:,:3].mean(1),U[:,3:].mean(1)],1),np.stack([K[:,:3].mean(1),K[:,3:].mean(1)],1)) for f,(g,U,K) in D.items()}
    for lab,n,q,FS in(('roads',78,1,('KITTI','DDAD','RELLIS-3D','FIORD')),('on foot',121,3,('NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD','FIORD')),('on foot, 85 places',85,3,('NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD','FIORD'))):
        for h in(1,.5,.25):
            o={}
            for f in FS:
                U,K=PP[f]; X=K+h*(U-K); m=[T.marks(*np.array([X[rng.choice(IX[f][j],size=min(q,len(IX[f][j])),replace=False)].mean(0) for j in rng.integers(len(IX[f]),size=n)]).T,(.01,.02,.03),200) for _ in range(80)]; o[f]=np.mean([[y[5],y[9],y[13],y[17]] for y in m],0)
            print('  %-20s lens x%.2f refuted, pass .01 .02 .03:'%(lab,h),' | '.join(f+' '+' '.join('%.2f'%y for y in v) for f,v in o.items()),'| mean',np.round(np.mean(list(o.values()),0),2))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
