"""HAMMER: farthest-off scenes, empty table against objects (X22 whole photos),
X28 step 2 counts (usable table pairs, arm, sensor)."""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Data, MODELS, RA  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
X28 = os.path.join(RA, 'experiments/X28_hammer_ruler')
res = {}
D = Data(with_x25=False)
s = 'HAMMER'
ids = D.ids[s]
pl = [D.place_label[s][k] for k in range(len(ids))]


def partner(i):
    path, fr = i.split('/')
    if '_naked_' in path:
        return None
    parts = path.split('_')  # sceneX, trajY, k
    return '%s_%s_naked_%s/%s' % (parts[0], parts[1], parts[2], fr)


pos = D.pos[s]
pairs = [(pos[i], pos[partner(i)]) for i in ids if partner(i) is not None and partner(i) in pos]
res['n_pairs'] = len(pairs)
scenes = sorted(set(pl))
out = {}
for cam in ('K', 'U'):
    per_model = {}
    for m in MODELS:
        e = D.x22[(m, 'W', cam)][s]
        sm = {}
        for sc in scenes:
            allidx = [k for k in range(len(ids)) if pl[k] == sc]
            pr = [(a, b) for a, b in pairs if pl[a] == sc]
            nk_all = [k for k in allidx if '_naked_' in ids[k]]
            ob_all = [k for k in allidx if '_naked_' not in ids[k]]
            sm[sc] = {'all': float(np.mean(e[allidx])),
                      'obj_paired': float(np.mean([e[a] for a, b in pr])) if pr else None,
                      'naked_paired': float(np.mean([e[b] for a, b in pr])) if pr else None,
                      'obj_all': float(np.mean(e[ob_all])) if ob_all else None,
                      'naked_all': float(np.mean(e[nk_all])) if nk_all else None,
                      'n_pairs': len(pr)}
        per_model[m] = sm
    # scene offsets c_j = median over the five models of the scene mean (X28 RULES 2.2)
    cj = {sc: float(np.median([per_model[m][sc]['all'] for m in MODELS])) for sc in scenes}
    far = sorted(scenes, key=lambda x: -cj[x])[:2]
    summ = {}
    for sc in scenes:
        row = {}
        for q in ('obj_paired', 'naked_paired', 'obj_all', 'naked_all', 'all'):
            vals = [per_model[m][sc][q] for m in MODELS]
            if any(v is None for v in vals):
                row[q] = None
                continue
            row[q] = {'mean5': float(np.mean(vals)), 'median5': float(np.median(vals)),
                      'per_model': {m: round(v, 4) for m, v in zip(MODELS, vals)}}
        row['n_pairs'] = per_model[MODELS[0]][sc]['n_pairs']
        summ[sc] = row
    out[cam] = {'c_j': cj, 'farthest_two': far, 'scenes': summ}
res['D5'] = out

# ---- X28 step 2a: usable table pairs per scene, global ln s per scene
rs = [json.loads(l) for l in open(os.path.join(X28, 'step2/step2_2a.jsonl'))]
main = [r for r in rs if r['run'] == 'main']
by = collections.defaultdict(list)
for r in main:
    by[r['a'].split('_')[0]].append(r)


def ang(u, v):
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.asarray(v, float) / np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


tab = {}
for sc, v in sorted(by.items()):
    res_alt = {}
    for basis in ('all_main', 'table_valid'):
        pool = [r for r in v if (basis == 'all_main' or r['ln_s']['table'] is not None)]
        med = np.median(np.array([r['normal_world'] for r in pool]), axis=0)
        med = med / np.linalg.norm(med)
        ut = [r for r in v if r['ln_s']['table'] is not None and ang(r['normal_world'], med) <= 30]
        res_alt[basis] = len(ut)
    ua = [r['ln_s']['all'] for r in v if r['ln_s']['all'] is not None]
    tab[sc] = {'n_main_pairs': len(v), 'table_usable': res_alt['all_main'],
               'table_usable_alt_median_over_table_valid': res_alt['table_valid'],
               'global_usable': len(ua), 'global_median_ln_s': float(np.median(ua))}
few = {sc: t['table_usable'] for sc, t in tab.items() if t['table_usable'] < 20}
few_alt = {sc: t['table_usable_alt_median_over_table_valid'] for sc, t in tab.items() if t['table_usable_alt_median_over_table_valid'] < 20}
res['X28_2a'] = {'per_scene': tab, 'too_few_table': few, 'too_few_table_alt': few_alt,
                 'max_abs_global_ln_s': max(abs(t['global_median_ln_s']) for t in tab.values())}

# ---- X28 step 2b: sensor against the makers' depth
rb = [json.loads(l) for l in open(os.path.join(X28, 'step2/step2_2b.jsonl'))]
sb = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rb:
    if r.get('ln') is None:
        continue
    sc = r['id'].split('_')[0]
    sb[sc]['all'].append(r['ln'])
    sb[sc]['naked' if '_naked_' in r['id'] else 'obj'].append(r['ln'])
res['X28_2b'] = {sc: {k: {'n': len(v), 'median_ln': float(np.median(v))} for k, v in d.items()} for sc, d in sb.items()}

json.dump(res, open(os.path.join(OUT, 'hammer_out.json'), 'w'), indent=1)
print('ok')
