import sys, json
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code')
import paper_numbers as P
import c1_score as c1
PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
for arm in 'UK':
    a = P.table(PUB, arm, [P.UK, P.UD, P.M2], False); b = P.table(PUB, arm, [P.M2, P.MA, P.UD, P.UK, P.FG, 'ensemble'], False)
    for s in P.THREE: print(arm, s, 'A8 photos', sum(map(len, a[s])), 'places', len(a[s]), '| PN2 part photos', sum(map(len, b[s])), 'places', len(b[s]))
v = json.load(open(f'{RA}/results/r4_C1/verdict.json'))
for s in c1.SETS + c1.FRESH:
    R = c1.rows([f'{RA}/results/r4_C1/runs/b{i}/panel/{s}.jsonl' for i in range(3)], lambda r: True)[s]
    print('net', s, len(R), 'sites', len({r['site'] for r in R}), sorted({r['site'] for r in R})[:12] if s == 'ETH3D' else '')
