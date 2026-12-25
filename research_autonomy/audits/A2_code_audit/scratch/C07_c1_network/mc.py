import sys, numpy as np
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code')
import c1_score as c
R=RA+'/results/r4_C1/runs'; runs=[f'{R}/b{i}' for i in range(3)]
F={s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in ['RELLIS-3D','ZEDD']}
for s in F:
    x=c.sites(F[s], lambda r: r['old']).mean(1); y=c.sites(F[s], lambda r: r['new']).mean(1)
    lo=[];hi=[]
    for seed in range(20):
        g=np.random.default_rng(seed); i=g.integers(len(x), size=(10000,len(x))); q=np.percentile(100*(1-y[i].mean(1)/x[i].mean(1)),[2.5,97.5]); lo.append(q[0]); hi.append(q[1])
    print(s, len(x), 'lower', np.round([min(lo), np.mean(lo), max(lo)],2), 'upper', np.round([min(hi), np.mean(hi), max(hi)],2))
