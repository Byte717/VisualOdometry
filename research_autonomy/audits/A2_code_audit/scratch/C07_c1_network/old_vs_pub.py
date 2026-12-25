import json, sys, numpy as np
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code')
import c1_score as c
D='/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
R=RA+'/results/r4_C1/runs'
for run in ('moge2','moge2_vitl_normal'):
  print(run)
  for s in c.SETS:
    P={r['filename']: -np.log(r['metric_scale']) for r in map(json.loads, open(f'{D}/{run}/{s}.jsonl')) if r['metric_scale'] and r['metric_scale']>0}
    rows=[json.loads(x) for x in open(f'{R}/b0/panel/{s}.jsonl')]
    d=np.array([r['e_old']-P[r['id']] for r in rows if r['id'] in P]); miss=sum(r['id'] not in P for r in rows)
    print(' ',s, len(rows), 'missing',miss, 'diff mean %.5f max|d| %.5f'%(d.mean(), np.abs(d).max()))
