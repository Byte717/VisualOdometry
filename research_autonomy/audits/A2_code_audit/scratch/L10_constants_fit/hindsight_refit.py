"""N230 (8.5 [4.6, 12.5], best constant in hindsight, own run): c1_score.compare holds q = .0612 fixed in every draw. Same sites, same draws (c1 style uniform resampling), q refitted per draw. Read-only."""
import sys, json, collections, numpy as np
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code'); import c1_score as c
runs=[f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
B={s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}
q=c.shift(B); print('hindsight q', q)
print('fixed (stored method)', np.round(c.compare(B, lambda r: r['old'], lambda r: r['old']+q)['gain'],1))
# refit: per draw, weights of photos = (site count in draw)/n_sites/photos_in_site per set, sets equal
N=4000; g=np.random.default_rng(0)
e=[];setw=[]
for s,R in B.items():
    S=collections.defaultdict(list); [S[r['site']].append(r['old']) for r in R]; keys=sorted(S); n=len(keys)
    i=g.integers(n, size=(N,n)); cnt=np.stack([np.bincount(row, minlength=n) for row in i])/n
    cnt=np.vstack([np.ones(n)/n, cnt])
    for j,k in enumerate(keys):
        for v in S[k]: e.append(v); setw.append(cnt[:, j]/len(S[k]))
e=np.array(e); W=np.stack(setw,1)  # draws x photos, each set sums 1
o=np.argsort(-e); C=np.cumsum(W[:,o],1); kk=-e[o][(C>=C[:,-1:]/2).argmax(1)]
num=(W*np.abs(e[None]+kk[:,None])).sum(1); den=(W*np.abs(e[None])).sum(1); gg=100*(1-num/den)
numf=(W*np.abs(e[None]+q)).sum(1); gf=100*(1-numf/den)
print('refit per draw: %.1f [%.1f, %.1f]'%(gg[0],*np.percentile(gg[1:],[2.5,97.5])), ' fixed same draws: %.1f [%.1f, %.1f]'%(gf[0],*np.percentile(gf[1:],[2.5,97.5])))
