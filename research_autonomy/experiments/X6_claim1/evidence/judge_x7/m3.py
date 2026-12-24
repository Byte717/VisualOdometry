"""M3 three ways. A = as written. B = A and also c (no tau^2 taken off) with the truth moved by tau both ways. C = tau^2 taken off at every shift. False pass = whole verdict passes although the true c is .10 or .15. Then the cost on redraws of exposed sets."""
import sys, numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code'); sys.dont_write_bytecode=True
import x6_score as S
from pow2lib import fresh
def three(a,b,W,tau,tp):
    T=dict(tau_total=tau,tau_place=tp); t=S.stats(a,b,W,T); v=S.verdict(t)['verdict']=='pass'
    if not v: return 0,0,0
    x=[S.stats(a+d,b+d,W,T) for d in(-tau,tau)]; return 1,min(q['c'][1] for q in x)>=.15,min(q['M3'][1] for q in x)>=.15
print('made up: share of runs with a full pass, A B C (true c in the first column)')
for lab,cp,sd,A,B,d,rp in(('no ruler fault',.6,.08,-.09,.03,0,0),('truth .02 too far',.6,.08,-.09,.03,-.02,0),('truth .03 too far',.6,.08,-.09,.03,-.03,0),('.014 fixed, .014 random',.6,.08,-.09,.03,-.0141,.0141),('other way: averages +.09 -.03, truth .02 too near',.6,.08,.09,-.03,.02,0),('c .15, truth .02 too far',.6,.08,-.083,.027,-.02,0)):
    tc=(cp*sd**2+A*B)/(sd**2+(A*A+B*B)/2); tau=max(.02,abs(d))
    for n in(78,105):
        o=[]
        for r in range(300):
            g=np.random.default_rng([9,r,n]); s=np.sqrt(cp)*sd*g.standard_normal(n); q=d+rp*g.standard_normal(n); a,b=(s+np.sqrt(1-cp)*sd*g.standard_normal(n)+m+q for m in(A,B)); o.append(three(a,b,S.draws(np.arange(n),r,300),tau,.012))
        print('  %-50s %+.2f %3d |'%(lab,tc,n),np.round(np.mean(o,0),2),flush=True)
print('redraws of exposed sets, tau .02 / .03')
Q={}
for kind,n,q,sets in(('roads',78,2,['KITTI','DDAD','RELLIS-3D','FIORD']),('foot',105,3,['NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD'])):
    for s in sets:
        for tau in(.02,.03):
            o=[]
            for r in range(120):
                g=np.random.default_rng([6,r,n]); X=fresh(g,s,n,q,1); o.append(three(X[:,:2].mean(1),X[:,2:4].mean(1),S.draws(np.arange(n),r,300),tau,tau))
            Q.setdefault((kind,tau),[]).append(np.mean(o,0)); print('  %-10s %.2f'%(s,tau),np.round(np.mean(o,0),2),end='')
        print(flush=True)
for t in(.02,.03): print(t,'roads',np.round(np.mean(Q['roads',t],0),2),'foot',np.round(np.mean(Q['foot',t],0),2),'both',np.round(np.mean(Q['roads',t],0)*np.mean(Q['foot',t],0),2))
