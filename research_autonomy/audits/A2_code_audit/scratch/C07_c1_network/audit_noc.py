import sys, json, numpy as np
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code')
import c1_score as c, c1_audit as a
R=RA+'/results/r4_C1/runs'; runs=[f'{R}/b{i}' for i in range(3)]
G=c.rows([f'{d}/gate.jsonl' for d in runs], lambda r: r['role']=='gate')
o=a.audit({f:v for f,v in G.items() if f!='CARLA'}, 20)
print('gate without CARLA within', o['within_family'], 'family avg', o['family_average'])
o=a.audit(G, 20); print('gate with CARLA within', o['within_family'])
# per-seed version of within slope (applied per seed), mean of slopes
for j in range(3):
    Gj={f:[dict(r,new=r['new'][j:j+1]) for r in v] for f,v in G.items()}
    print('seed',j, round(a.audit(Gj,2)['within_family']['slope'],3))
# shift per family on stop sites
T=c.rows([f'{d}/gate.jsonl' for d in runs], lambda r: r['role']=='stop')
print('shift all', c.shift(T), {f: round(c.shift({f:v}),4) for f,v in T.items()})
print('shift without CARLA', c.shift({f:v for f,v in T.items() if f!='CARLA'}))
