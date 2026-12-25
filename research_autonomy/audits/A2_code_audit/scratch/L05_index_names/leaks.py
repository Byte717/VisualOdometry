import json, sys
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code'); import c1_score as c
L = json.load(open(RA+'/results/r4_C1/leaks.json')); print({k: (type(v).__name__, list(v)[:3] if isinstance(v, dict) else None) for k, v in L.items()})
G = c.rows([f'{RA}/results/r4_C1/runs/b{i}/gate.jsonl' for i in range(3)], lambda r: r['role'] == 'gate')
for f in ('ARKitScenes', 'Argoverse2'):
    R = G[f]; print(f, 'views', len(R), 'sites', len({r['site'] for r in R}), 'example id', R[0]['id'], 'site', R[0]['site'])
a = L['ARKitScenes_poster_views']['gate']; b = L['Argoverse2_within_30m']['gate']
print('ARKit leak list', len(a), a[:2], 'matched views', sum(r['id'] in a for r in G['ARKitScenes']), 'sites hit', len({r['site'] for r in G['ARKitScenes'] if r['id'] in a}))
print('AV2 leak list', len(b), b[:2], 'matched sites', len({r['site'] for r in G['Argoverse2'] if r['site'] in b}))
