import json,sys,os
RA='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0,RA+'/code')
import c1_score as c
for s in ['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER','ZEDD','RELLIS-3D','FIORD']:
    R=[json.loads(l) for l in open(f'{RA}/results/r4_C1/runs/b0/panel/{s}.jsonl')]
    R0=[r for r in R if r['v']==0]
    print(s, len(R), len(R0), len({c.site(s,r) for r in R0}))
