"""M311.w1/w2 (constant with the true camera on ten exposed sets, cut photos) and M361.2 (four-model average on
the 100 photos of Table 7). Writes out_ten.json"""
import sys, json
sys.path.insert(0, '.')
from lib import *

C = 0.0407
out = {}
b, z = load_npz()
LATER = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}
R2 = {}
for s, f in LATER.items():
    rows = list(jload_gz(ROOT + f'/experiments/R2/gate1_records/{f}.jsonl.gz'))
    R2[s] = rows
    r = [x for x in rows if x['arm'] == 'moge2/K']
    b.add_set(s, [x['id'] for x in r], [x['scene'] for x in r])
    b.add('moge2_withK', s, [x['e_med'] for x in r])
    ru = {x['id']: x['e_med'] for x in rows if x['arm'] == 'moge2/U'}
    b.add('moge2', s, [ru[x['id']] for x in r])
TEN = SEVEN + list(LATER)
res = {}
for s in TEN:
    sd = b.sets[s]
    A = sd.place_mean(np.abs(b.err['moge2_withK'][s] + C))
    Bv = sd.place_mean(np.abs(b.err['moge2_withK'][s]))
    pt = 100 * (1 - A.mean() / Bv.mean())
    if sd.P <= 10:
        Cs, cnt = exact_draws(sd.P)
        g = 100 * (1 - (Cs @ A) / (Cs @ Bv))
        lo, hi = exact_pct(g, cnt, .025), exact_pct(g, cnt, .975)
        ci = [lo['linear'], hi['linear']]
        exact = True
    else:
        rng = np.random.default_rng(0)
        Wt = rng.multinomial(sd.P, np.full(sd.P, 1 / sd.P), size=10000).astype(float)
        ci = pct(100 * (1 - (Wt @ A) / (Wt @ Bv)))
        exact = False
    res[s] = dict(P=sd.P, point=float(pt), ci=ci, exact=exact, raised=bool(pt < 0), shown=bool(ci[1] < 0))
out['constK_ten'] = res
out['M311.w1'] = sum(v['raised'] for v in res.values())
out['M311.w2'] = sum(v['raised'] and v['shown'] for v in res.values())
out['RELLIS_moge2_U_K_M'] = [float(b.sets['RELLIS-3D'].place_mean(np.abs(b.err[m]['RELLIS-3D'])).mean()) for m in ('moge2', 'moge2_withK')]

# M361.2: average of four models (Table 1 four), unknown camera, on the 100 photos of Table 7, all photos equal
ids = [json.loads(l)['id'] for l in open(ROOT + '/results/r4_B/b1_stage1.jsonl')]
runs = [str(r) for r in z['runs']]
four = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
pos = {(str(s), str(f)): i for i, (s, f) in enumerate(zip(z['ds'], z['fn']))}
e_avg, e_ensarm, missing = [], [], []
for pid in ids:
    s, rest = pid.split('/', 1)
    if s in LATER:
        rows = {x['arm']: x['e_med'] for x in R2[s] if x['id'] == rest}
        if not rows:
            missing.append(pid)
            continue
        e_avg.append(np.mean([rows[m + '/U'] for m in four]))
        e_ensarm.append(rows['ensemble/U'])
    else:
        key = (s, rest)
        if key not in pos:
            missing.append(pid)
            continue
        i = pos[key]
        v = np.mean([z['E'][i, runs.index(m)] for m in four])
        e_avg.append(v)
        e_ensarm.append(v)
e_avg, e_ensarm = np.array(e_avg), np.array(e_ensarm)
out['M361.2'] = dict(n=len(e_avg), missing=missing, mean_abs_avg_of_errors=float(np.mean(np.abs(e_avg))),
                     mean_abs_with_ensemble_maps_on_later_sets=float(np.mean(np.abs(e_ensarm))),
                     rms=float(np.sqrt(np.mean(e_ensarm ** 2))), sd=float(np.std(e_ensarm, ddof=1)),
                     median_abs=float(np.median(np.abs(e_ensarm))))
json.dump(out, open('out_ten.json', 'w'), indent=1)
print(json.dumps(out, indent=0))
