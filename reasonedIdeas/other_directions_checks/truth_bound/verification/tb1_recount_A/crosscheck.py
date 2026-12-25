"""Cross-check place means / SD with a bincount route, straight from the files."""
import gzip, json, sys
import numpy as np
R = sys.argv[1] + '/research_autonomy'
T = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
Z = np.load(f'{R}/results/dimed_errors/errors_44runs.npz')
runs = [str(r) for r in Z['runs']]
for s, run in (('DDAD', 'depthpro2_h'), ('NYUv2', 'moge2_vitl_normal'), ('KITTI', 'unidepth_v2_vitb'), ('iBims-1', 'foundationgeo'), ('HAMMER', 'depthpro2_h'), ('DIODE', 'moge2'), ('ETH3D', 'metricanything_pointmap')):
    p = np.array(T['sets'][s]['place']); _, inv = np.unique(p, return_inverse=True)
    e = Z['E'][Z['ds'] == s][:, runs.index(run)]
    pm = np.bincount(inv, e) / np.bincount(inv)
    print(s, run, round(float(np.sqrt(np.mean((pm - pm.mean())**2))), 5))
# ZEDD foundationgeo/U and RELLIS MoGe line
for s, f in (('ZEDD', 'zedd'),):
    rows = [json.loads(l) for l in gzip.open(f'{R}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')]
    eT = np.array(T['sets'][s]['e']); p = np.array(T['sets'][s]['place'])
    mu = {r['id']: r['e_med'] for r in rows if r['arm'] == 'moge2/U'}; fg = {r['id']: r['e_med'] for r in rows if r['arm'] == 'foundationgeo/U'}
    ids = [min(mu, key=lambda k: abs(mu[k] - x)) for x in eT[0]]
    _, inv = np.unique(p, return_inverse=True); e = np.array([fg[i] for i in ids])
    pm = np.bincount(inv, e) / np.bincount(inv); print(s, 'foundationgeo/U', round(float(pm.std()), 5))
p = np.array(T['sets']['RELLIS-3D']['place']); _, inv = np.unique(p, return_inverse=True); e = np.array(T['sets']['RELLIS-3D']['e'])[:2].mean(0)
pm = np.bincount(inv, e) / np.bincount(inv); print('RELLIS-3D MoGe line', round(float(pm.std()), 5))
