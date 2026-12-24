"""Chance of a pass with the corrected M3 by ruler bound, redraws of exposed sets."""
import sys, numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code'); sys.dont_write_bytecode=True
import x6_score as S
from pow2lib import fresh
Q={}
for kind,n,q,sets in(('roads',78,2,['KITTI','DDAD','RELLIS-3D','FIORD']),('foot',105,3,['NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD'])):
    for s in sets:
        for r in range(150):
            g=np.random.default_rng([8,r,n]); X=fresh(g,s,n,q,1); a,b=X[:,:2].mean(1),X[:,2:4].mean(1); W=S.draws(np.arange(n),r,300)
            for tau in(.01,.015,.02,.025,.03):
                t=S.stats(a,b,W,dict(tau_total=tau,tau_place=tau)); v=S.verdict(t)['verdict']; ok=v=='pass' and min(S.stats(a+d,b+d,W)['c'][1] for d in(-tau,tau))>=.15; Q.setdefault((kind,tau),[]).append([ok,v=='refuted'])
for tau in(.01,.015,.02,.025,.03): a,b=(np.mean(Q[k,tau],0) for k in('roads','foot')); print(tau,'roads',np.round(a,2),'foot',np.round(b,2),'both pass %.2f, some refuted %.2f'%(a[0]*b[0],1-(1-a[1])*(1-b[1])))
