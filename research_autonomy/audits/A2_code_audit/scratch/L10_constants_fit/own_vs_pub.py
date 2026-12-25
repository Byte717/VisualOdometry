import sys, json, numpy as np
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code'); import c1_score as c
runs=[f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
B={s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}
k=json.load(open(RA+'/results/r4_C1/verdict.json'))['shift']
old=lambda r: r['old']; plus=lambda r: r['old']+k
print('own run all seven', np.round(c.compare(B, old, plus)['gain'],1))
print('own run without DIODE', np.round(c.compare({s:R for s,R in B.items() if s!='DIODE'}, old, plus)['gain'],1))
# published per-photo vs own per-photo
pub='/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main/moge2'
for s in c.SETS:
    P={}
    for l in open(f'{pub}/{s}.jsonl'):
        r=json.loads(l); P[r['filename']]=-np.log(r['metric_scale'])
    d=np.array([r['old']-P[r['id']] for r in B[s]])
    print(s, 'own-pub median diff %.4f, mean abs diff %.4f, n %d'%(np.median(d), np.mean(np.abs(d)), len(d)))
# hindsight on own and published
print('best const own', c.shift(B))
