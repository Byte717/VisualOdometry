"""Marks M1-M3 with x6_score's own functions. Exposed sets redrawn as fresh ones: n places, q photos each. Old and new line table."""
import sys, numpy as np
sys.path.insert(0,'/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code'); sys.dont_write_bytecode=True
import x6_score as S
Z=np.load('/private/tmp/claude-501/s/926784174036/scratchpad/judge_x7/e.npz'); T={'old':([0,1,4],[2,3]),'new':([0,1],[2,3])}
def fresh(g,s,n,q):
    e,p=Z[s+'/e'][0],Z[s+'/p']; k=p.max()+1; o=[]
    for j in g.integers(k,size=n):
        i=np.flatnonzero(p==j); o.append(e[:,g.choice(i,min(q,len(i)),replace=False)].mean(1))
    return np.array(o)
def lab(X,L,W,tau): t=S.stats(X[:,L[0]].mean(1),X[:,L[1]].mean(1),W,dict(tau_total=tau,tau_place=tau)); v=S.verdict(t); return t,v
R=int(sys.argv[1]); OUT={}
for kind,n,q,sets in(('roads',78,2,['KITTI','DDAD','RELLIS-3D','FIORD']),('foot',105,3,['NYUv2','ETH3D','iBims-1','DIODE','HAMMER','ZEDD'])):
    for s in sets:
        a={}
        for r in range(R):
            g=np.random.default_rng([5,r,n]); X=fresh(g,s,n,q); W=S.draws(np.arange(n),r,300)
            for l in T:
                for tau in(.02,.03):
                    t,v=lab(X,T[l],W,tau); h=v['marks_held']; a.setdefault((l,tau),[]).append([v['verdict']=='pass',v['verdict']=='refuted','M1' in h,'M2' in h,'M3' in h,h[:2]==['M1','M2'],'M1' in h and 'M2' in h and 'M3' not in h,t['c'][0],t['c_place'][0]])
        print(kind,'%-10s'%s,' || '.join('%s %.2f: pass %.2f ref %.2f | M %.2f %.2f %.2f | M1+M2 %.2f, no M3 %.2f | c %+.2f cp %+.2f'%(l,tau,*(lambda m:(m[0],m[1],*m[2:5],m[5],m[6],m[7],m[8]))(np.mean(v,0))) for (l,tau),v in a.items() if tau==.02 or l=='new'),flush=True)
        for k,v in a.items(): OUT.setdefault((kind,)+k,[]).append(np.mean(v,0)[:2])
for k,v in OUT.items(): print(k,'mean pass %.2f refuted %.2f'%tuple(np.mean(v,0)))
for l in T:
    for tau in(.02,.03): a,b=np.mean(OUT['roads',l,tau],0),np.mean(OUT['foot',l,tau],0); print('both sets',l,tau,'pass %.2f, some refuted %.2f'%(a[0]*b[0],1-(1-a[1])*(1-b[1])))
