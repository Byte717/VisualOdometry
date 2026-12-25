import json, collections, numpy as np
ENS=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
for f in ['zedd','rellis','fiord']:
    R=collections.defaultdict(dict)
    for r in map(json.loads, open(f'g1/{f}/arms.jsonl')): R[r['id']][r['arm']]=r
    sc=collections.Counter(next(iter(v.values()))['scene'] for v in R.values())
    print(f, 'photos',len(R),'sites',len(sc),'per site min/max',min(sc.values()),max(sc.values()))
    for reg in 'UK':
        d=[];dn=[];dlz=[]
        d5=[]
        for i,v in R.items():
            e=v[f'ensemble/{reg}']
            ns=[v[f'{m}/{reg}']['n'] for m in ENS]
            dn.append(max(ns)-min(ns)); 
            if e['n']==min(ns)==max(ns):
                d.append(e['lp']-np.mean([v[f'{m}/{reg}']['lp'] for m in ENS]))
                d5.append(e['lp']-np.mean([v[f'{m}/{reg}']['lp'] for m in ENS+['moge2']]))
            dlz.append(e['n'] - min(ns))
        d=np.array(d); print(' ',reg,'n equal across members on',sum(np.array(dn)==0),'of',len(dn),'ens n - min member n max',max(dlz),'| lp(ens)-mean4 lp: max abs',np.abs(d).max() if len(d) else None,'| vs mean5 max abs',np.abs(d5).max() if len(d5) else None)
