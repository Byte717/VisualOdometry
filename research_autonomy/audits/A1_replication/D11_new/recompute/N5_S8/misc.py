"""Other rows of N5_S8: cut-photo agreement, NYUv2 whole vs cut, HAMMER published
runs, HAMMER truth scatter (exact), X24 cells, 191 older photos (E020), X17 counts."""
import collections
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Data, SETS7, SETS6, MODELS, FOUR, CONST, draws, word, RA  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(RA)
res = {}


def pubname(m, cam):
    return m if cam == 'U' else m + '_withK'


D = Data(with_x25=False)
D.set_places('scans')

# ---- place counts (Table 4 check)
res['place_counts'] = dict(D.nplace)

# ---- M622.1: our cut photos (frame L, 179) against the published errors
agree = {}
for m in MODELS:
    for cam in ('U', 'K'):
        diffs = []
        perset = {}
        for s in SETS6:
            v = D.x22[(m, 'L', cam)][s]
            ok = ~np.isnan(v)
            d = v[ok] - D.pub[pubname(m, cam)][s][ok]
            diffs.append(d)
            perset[s] = float(np.median(np.abs(d)))
        d = np.concatenate(diffs)
        agree['%s/%s' % (m, cam)] = {'n': int(d.size), 'median_abs': float(np.median(np.abs(d))),
                                     'abs_median_signed': float(abs(np.median(d))), 'perset_median_abs': perset}
res['M622.1'] = agree

# whole photos against published (middle photo over the 179) for context of .018 to .040 (not a row)
whole_vs = {}
for m in MODELS:
    for cam in ('U', 'K'):
        diffs = []
        for s in SETS6:
            v = D.x22[(m, 'L', cam)][s]
            ok = ~np.isnan(v)
            diffs.append(D.x22[(m, 'W', cam)][s][ok] - D.pub[pubname(m, cam)][s][ok])
        d = np.concatenate(diffs)
        whole_vs['%s/%s' % (m, cam)] = float(np.median(np.abs(d)))
res['whole_vs_pub_179'] = whole_vs

# ---- M677.w2: NYUv2, camera unknown: whole (stored) photo nearer than the loader's cut photo
ny = {}
s = 'NYUv2'
for m in MODELS:
    w = D.x22[(m, 'W', 'U')][s]
    c = D.pub[pubname(m, 'U')][s]
    pw = D.place_mean(s, w).mean()
    pc = D.place_mean(s, c).mean()
    ny[m] = {'places_equal_mean_whole_minus_cut': float(pw - pc),
             'photos_equal_mean_diff': float(np.mean(w - c)),
             'median_paired_diff': float(np.median(w - c))}
    L = D.x22[(m, 'L', 'U')][s]
    ok = ~np.isnan(L)
    ny[m]['median_diff_on_L_photos_whole_minus_ourcut'] = float(np.median(w[ok] - L[ok]))
res['M677.w2'] = ny

# ---- HAMMER published runs with the true camera (25)
runs = D.runs
withK = [r for r in runs if r.endswith('_withK')]
noK = [r for r in runs if not r.endswith('_withK')]
paired_noK = [r for r in noK if r + '_withK' in runs]
onlyU = [r for r in noK if r + '_withK' not in runs]
true_runs = withK + onlyU  # the two DIMED runs without suffix that DIMED has only with the camera
s = 'HAMMER'
ham = {}
for r in true_runs:
    pm = D.place_mean(s, D.pub[r][s])
    ham[r] = {'mean': float(pm.mean()), 'scene_means': {n: float(x) for n, x in zip(D.place_names[s], pm)}}
res['HAMMER_true_runs'] = {'n_runs': len(true_runs), 'runs': ham,
                           'n_positive': sum(v['mean'] > 0 for v in ham.values()),
                           'median_run_mean': float(np.median([v['mean'] for v in ham.values()]))}
res['the18'] = [r for r in paired_noK if r != 'moge2']
res['onlyU_runs'] = onlyU
res['withK_only'] = [r for r in withK if r[:-6] not in runs]

# ---- M655.1: of the 18 runs, how many not run on whole photos (X22 models)
x22_models = sorted(set(k[0] for k in D.x22))
res['M655.1'] = {'x22_models': x22_models,
                 'of18_run_whole': [r for r in res['the18'] if r in x22_models],
                 'of18_not_run_whole': len([r for r in res['the18'] if r not in x22_models])}

# ---- M685.10: HAMMER truth scatter that alone gives c_place (published, U, cut), exact
s = 'HAMMER'
a = (D.place_mean(s, D.pub['moge2'][s]) + D.place_mean(s, D.pub['metricanything_pointmap'][s])) / 2
b = (D.place_mean(s, D.pub['unidepth_v2'][s]) + D.place_mean(s, D.pub['unik3d'][s])) / 2


def scatter(a, b):
    ac = a - a.mean(axis=-1, keepdims=True)
    bc = b - b.mean(axis=-1, keepdims=True)
    cov = (ac * bc).mean(axis=-1)
    va = (ac * ac).mean(axis=-1)
    vb = (bc * bc).mean(axis=-1)
    return cov, va, vb


cov, va, vb = scatter(a, b)
n = len(a)
idx = np.array(list(itertools.product(range(n), repeat=n)))
covb, vab, vbb = scatter(a[idx], b[idx])
sig = np.sqrt(np.clip(covb, 0, None))
signed = np.sign(covb) * np.sqrt(np.abs(covb))
methods = ['linear', 'lower', 'higher', 'nearest', 'midpoint']
res['M685.10'] = {
    'n_places': n, 'point': float(np.sqrt(max(cov, 0))), 'c_place': float(2 * cov / (va + vb)),
    'rms_a': float(np.sqrt(va)), 'rms_b': float(np.sqrt(vb)),
    'lo_alts': {mm: float(np.percentile(sig, 2.5, method=mm)) for mm in methods},
    'hi_alts': {mm: float(np.percentile(sig, 97.5, method=mm)) for mm in methods},
    'signed_lo_alts': {mm: float(np.percentile(signed, 2.5, method=mm)) for mm in methods},
    'share_cov_negative': float(np.mean(covb < 0)),
    'n_draws': int(len(idx)),
    'place_names': D.place_names[s],
}

# ---- X24 against X22 on the whole photos
X24 = os.path.join(RA, 'experiments/X24_x22_audit')
rows = []
for m in MODELS:
    for line in open(os.path.join(X24, 'records/x24_%s.jsonl' % m)):
        r = json.loads(line)
        if 'set' in r:
            rows.append(r)
W = [r for r in rows if r['frame'] == 'W']
cells = collections.defaultdict(list)
for r in W:
    x = D.x22rec[(r['set'], r['id'], r['model'], 'W', r['cam'])]
    cells[(r['set'], r['model'], r['cam'])].append((r, x))
cellres = {}
for key, lst in sorted(cells.items()):
    d = np.array([r['e'] - x['e'] for r, x in lst])
    ntr = all(r['n_truth'] == x['n_truth'] for r, x in lst)
    fed = all(list(r['fed']) == list(x['fed']) for r, x in lst)
    tok = True
    if key[1] in ('moge2', 'metricanything_pointmap', 'foundationgeo'):
        tok = all(r['tokens'] == x['tokens'] for r, x in lst)
    med = float(np.median(np.abs(d)))
    mx = float(np.max(np.abs(d)))
    n02 = int(np.sum(np.abs(d) > 0.02))
    if med <= 0.002 and mx <= 0.02 and ntr and fed and tok:
        mark = 'same'
    elif med > 0.01 or n02 >= 2 or not ntr or not fed:
        mark = 'differs'
    else:
        mark = 'close'
    cellres['|'.join(key)] = {'n': len(lst), 'median_abs': med, 'max_abs': mx, 'n_above_.02': n02,
                              'n_truth_equal': ntr, 'fed_equal': fed, 'tokens_equal': tok, 'mark': mark,
                              'mean_d': float(np.mean(d))}
pp = [json.loads(l) for l in open(os.path.join(X24, 'records_pp/pp.jsonl'))]
ppA = {r['id']: r for r in pp if r.get('arm') == 'A'}
ppB = {r['id']: r for r in pp if r.get('arm') == 'B'}
dcx = [ppA[i]['cx'] - ppB[i]['cx'] for i in ppA if i in ppB]
dcy = [ppA[i]['cy'] - ppB[i]['cy'] for i in ppA if i in ppB]
res['X24'] = {
    'n_whole_photos': len(set((r['set'], r['id']) for r in W)),
    'n_cells': len(cellres),
    'n_same': sum(v['mark'] == 'same' for v in cellres.values()),
    'not_same': {k: v for k, v in cellres.items() if v['mark'] != 'same'},
    'photos_per_set': {s2: len(set(r['id'] for r in W if r['set'] == s2)) for s2 in SETS6},
    'pp_dcx': sorted(set(round(x, 6) for x in dcx)), 'pp_dcy': sorted(set(round(x, 6) for x in dcy)),
    'pp_pairs': len(dcx),
}

# ---- 191 older photos (E020) : uncut, own masks, score ln of ratio of medians
E020 = os.path.join(REPO, 'research_reset/experiments/E020_camera_consistency')
coh = json.load(open(os.path.join(REPO, 'DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json')))['domains']
rec = {}
for line in open(os.path.join(E020, 'records_moge2_vitl.jsonl')):
    r = json.loads(line)
    dom, k = r['sample_id'].rsplit('_', 1)
    ent = coh[dom]['entries'][int(k)]
    assert ent['index'] == int(k)
    setname = {'nyu': 'NYUv2', 'kitti': 'KITTI', 'eth3d': 'ETH3D', 'diode_indoor': 'DIODE', 'diode_outdoor': 'DIODE'}[dom]
    src = ent['source']
    if setname == 'NYUv2':
        place = 'block%04d' % (int(src) // 8)
        assert place == ent['scene']
    elif setname == 'DIODE':
        place = '/'.join(src.split('/')[1:4])  # indoors/scene/scan
    elif setname == 'KITTI':
        place = src.split('/')[0]
    else:
        place = src.split('/')[0]
    rec.setdefault(setname, []).append((place, r['full_U']['log_scale'], r['full_K']['log_scale'], src))
e020 = {'n_photos': sum(len(v) for v in rec.values()), 'per_set': {k: len(v) for k, v in rec.items()},
        'n_sets': len(rec), 'places': {k: len(set(p for p, *_ in v)) for k, v in rec.items()}}


def boot_gain_set(rows, cam_idx, seeds, B):
    places = sorted(set(r[0] for r in rows))
    pi = np.array([places.index(r[0]) for r in rows])
    e = np.array([r[cam_idx] for r in rows], dtype=float)
    npl = len(places)
    cnt = np.bincount(pi, minlength=npl)
    pm_ref = np.bincount(pi, weights=np.abs(e), minlength=npl) / cnt
    pm_mod = np.bincount(pi, weights=np.abs(e + CONST), minlength=npl) / cnt
    point = 100 * (1 - pm_mod.mean() / pm_ref.mean())
    out = []
    for sd in seeds:
        C = draws({'x': npl}, ['x'], sd, B)['x']
        g = 100 * (1 - (C @ pm_mod) / (C @ pm_ref))
        out.append(np.percentile(g, [2.5, 97.5]))
    return point, np.array(out), npl


S6 = {}
for setname in ('NYUv2', 'ETH3D', 'DIODE', 'KITTI'):
    p, iv, npl = boot_gain_set(rec[setname], 2, range(1, 11), 1000)
    p2, iv2, _ = boot_gain_set(rec[setname], 2, range(201, 221), 10000)
    p3, iv3, _ = boot_gain_set(rec[setname], 2, range(301, 321), 1000)
    S6[setname] = {'point': p, 'n_places': npl,
                   'lo_mean': float(iv[:, 0].mean()), 'hi_mean': float(iv[:, 1].mean()),
                   'lo_sd': float(iv[:, 0].std(ddof=1)), 'hi_sd': float(iv[:, 1].std(ddof=1)),
                   'seeds20_B10000_below0': int(np.sum(iv2[:, 1] < 0)), 'seeds20_B10000_above0': int(np.sum(iv2[:, 0] > 0)),
                   'seeds20_B1000_below0': int(np.sum(iv3[:, 1] < 0))}
e020['S6_const_true_uncut'] = S6
res['E020'] = e020

# ---- X17
x17 = [json.loads(l) for l in open(os.path.join(RA, 'results/x17/records.jsonl'))]
ids = sorted(set(r['id'] for r in x17))
days = collections.Counter(i.split('_drive')[0] for i in ids)
res['X17'] = {'n_photos': len(ids), 'days': dict(days), 'cameras': sorted(set(i.split('/')[1] for i in ids)),
              'n_drives': len(set(r['scene'] for r in x17)), 'model_fields': sorted(set(r.get('model', '-') for r in x17))}

json.dump(res, open(os.path.join(OUT, 'misc_out.json'), 'w'), indent=1)
print('ok')
