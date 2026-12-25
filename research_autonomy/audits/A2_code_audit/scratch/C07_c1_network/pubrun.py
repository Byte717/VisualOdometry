import sys, json, numpy as np
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code')
import c1_score as c
D='/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main/moge2'
R=RA+'/results/r4_C1/runs'; runs=[f'{R}/b{i}' for i in range(3)]
v=json.load(open(RA+'/results/r4_C1/verdict.json')); k=v['shift']
B={s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}
P={s:{r['filename']: -np.log(r['metric_scale']) for r in map(json.loads, open(f'{D}/{s}.jsonl')) if r['metric_scale'] and r['metric_scale']>0} for s in c.SETS}
Bp={s:[dict(r, old=P[s][r['id']]) for r in R] for s,R in B.items()}
old=lambda r: r['old']; plus=lambda r: r['old']+k; new=lambda r: r['new']
print('own run   const alone', np.round(c.compare(B,old,plus)['gain'],1), {s: round(c.compare({s:B[s]},old,plus)['gain'][0],1) for s in c.SETS})
print('published const alone', np.round(c.compare(Bp,old,plus)['gain'],1), {s: round(c.compare({s:Bp[s]},old,plus)['gain'][0],1) for s in c.SETS})
print('published macro old', round(c.compare(Bp,old,plus)['old'],4), 'own', round(v['macro']['old'],4))
