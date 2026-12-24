"""(1) set-level false holds: B marks at their border. (2) How near MoGe-2 must read for a 3 % gain, from the exposed sets themselves. (3) A made-up KITTI: opposite averages, shared places: what the marks say."""
import sys, numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code'); sys.dont_write_bytecode=True
import x6_score as S
Z=np.load('e.npz'); C=.0407
G={}
for s in('NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER','ZEDD','RELLIS-3D','FIORD'):
    p=Z[s+'/p']; P=lambda x:(np.bincount(p,x)/np.bincount(p)).mean()
    for q in(0,1): e=Z[s+'/e'][q,0]; G[s,q]=(P(e),100*(1-P(abs(e+C))/P(abs(e))))
for q in(0,1): print('camera' if q else 'no camera',sorted((round(a,3),round(b,1),s) for (s,k),(a,b) in G.items() if k==q))
print('made-up KITTI: averages -.13/+.05, place spread .07, c_place .69, ruler .01')
for n in(78,105):
    o=[]
    for r in range(300):
        g=np.random.default_rng([4,r,n]); s=np.sqrt(.69)*.07*g.standard_normal(n); q=.01*g.standard_normal(n); a,b=(s+np.sqrt(.31)*.07*g.standard_normal(n)+m+q for m in(-.13,.05)); t=S.stats(a,b,S.draws(np.arange(n),r,300),dict(tau_total=.02,tau_place=.02)); v=S.verdict(t); h=v['marks_held']; o.append([*(m in h for m in S.MARKS),v['verdict']=='pass','c' in v['refuted_by'],'c_place' in v['refuted_by'],t['gain'][0],1-np.sqrt((1+t['c_place'][0])/2)])
    print(n,'M1 M2 M3 pass | refuted by c, by c_place | gain, gain around averages',np.round(np.mean(o,0),2))
