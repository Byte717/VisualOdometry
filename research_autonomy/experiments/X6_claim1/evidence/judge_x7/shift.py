"""Made-up places. s shared, own parts, set averages A,B; ruler: fixed part d (same at every place) + random part, tau_total covers both. Does M3 pass when the TRUE c (without ruler) is low? Does c refute when the TRUE c is .35 or more? Tight = M3 must also hold with the truth moved by tau_total both ways."""
import sys, numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code'); sys.dont_write_bytecode=True
import x6_score as S
R=300
def go(n,cp,sd,A,B,d,rp,tt,tp):
    o=[]
    for r in range(R):
        g=np.random.default_rng([9,r,n]); s=np.sqrt(cp)*sd*g.standard_normal(n); a,b=(s+np.sqrt(1-cp)*sd*g.standard_normal(n)+m for m in(A,B)); q=d+rp*g.standard_normal(n); W=S.draws(np.arange(n),r,400); a,b=a+q,b+q
        t=S.stats(a,b,W,dict(tau_total=tt,tau_place=tp)); v=S.verdict(t); lo=[S.stats(a+h,b+h,W,dict(tau_total=tt,tau_place=tp))['M3'][1] for h in(-tt,tt)]; hi=[S.stats(a+h,b+h,W)['c'][2] for h in(-tt,tt)]
        m3=t['M3'][1]>=.15; o.append([v['verdict']=='pass',m3,m3 and min(lo)>=.15,v['verdict']=='pass' and min(lo)>=.15,'c' in v['refuted_by'],'c' in v['refuted_by'] and max(hi)<.25,t['c'][0]])
    return np.mean(o,0)
print('world | true c | n | pass, M3, M3 tight, pass tight | c refutes, c refutes also with shifted truth | c seen')
for lab,cp,sd,A,B,d in(('low true c, no ruler fault',.6,.08,-.09,.03,0),('low true c, ruler -.02',.6,.08,-.09,.03,-.02),('low true c, ruler -.03',.6,.08,-.09,.03,-.03),('low true c, small gap',.35,.08,-.06,.01,0),('  same, ruler -.02',.35,.08,-.06,.01,-.02),
    ('good, avgs -.03/.01',.6,.08,-.03,.01,0),('good, avgs -.05/.03',.6,.08,-.05,.03,0),('good, avgs -.05/.03, ruler +.02',.6,.08,-.05,.03,.02),('good, avgs -.06/-.02, ruler +.02',.6,.08,-.06,-.02,.02),('good, .10 spread, 0/0',.55,.10,0,0,0)):
    tc=(cp*sd**2+A*B)/(sd**2+(A*A+B*B)/2)
    for n in(78,105):
        tt=max(.02,abs(d)); m=go(n,cp,sd,A,B,d,.01,tt,.012); print('%-36s %+.2f %3d | %.2f %.2f %.2f %.2f | %.2f %.2f | %+.2f'%(lab,tc,n,*m))
