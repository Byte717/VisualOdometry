import json, collections, numpy as np
ENS=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
tot=[]
for f in ['zedd','rellis','fiord']:
    R=collections.defaultdict(dict)
    for r in map(json.loads, open(f'g1/{f}/arms.jsonl')): R[r['id']][r['arm']]=r
    for reg in 'UK':
        a=np.array([R[i][f'ensemble/{reg}']['e_med'] for i in R]); b=np.array([np.mean([R[i][f'{m}/{reg}']['e_med'] for m in ENS]) for i in R])
        print(f,reg,'mean|e| pixel-avg %.4f  avg-of-e %.4f  max|diff| %.4f mean diff %.4f'%(np.abs(a).mean(),np.abs(b).mean(),np.abs(a-b).max(),(a-b).mean()))
