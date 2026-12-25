"""Held-out (check, role 'gate') places of the training families: trained network vs MoGe-2
(reduced setting, e_old in gate.jsonl). Full views (v = 0), views equal within a place, places
equal within a family. Network error per view: mean over the three starts of |e_new|.
Places: (part, scene) so MetricScenes photo and video places stay distinct (pooled in one family).
"""
import sys
import json
import collections
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network')
from common import RA, HERE, SetData, A_point, gain, boot_interval

FAMS = ['ARKitScenes', 'Argoverse2', 'CARLA', 'Hypersim', 'MetricScenes', 'PanoInfinigen', 'TartanAirV2']


def load(role='gate', vs=(0,)):
    runs = {}
    for b in ['b0', 'b1', 'b2']:
        runs[b] = {(r['part'], r['id'], r['v'], r['role']): r for r in
                   (json.loads(l) for l in open(RA + 'results/r4_C1/runs/%s/gate.jsonl' % b))}
    keys = [k for k in runs['b0'] if k[3] == role and k[2] in vs]
    for b in runs:
        assert set(k for k in runs[b] if k[3] == role and k[2] in vs) == set(keys)
    data = collections.defaultdict(lambda: dict(ids=[], e_old=[], e_new=[], places=[], scene=[]))
    for k in keys:
        r0 = runs['b0'][k]
        d = data[r0['family']]
        d['ids'].append(r0['id'])
        d['e_old'].append(r0['e_old'])
        d['e_new'].append([runs[b][k]['e_new'] for b in ['b0', 'b1', 'b2']])
        d['places'].append(r0['part'] + '|' + r0['scene'])
        d['scene'].append(r0['scene'])
        for b in runs:
            assert runs[b][k]['e_old'] == r0['e_old']
    for f in data:
        data[f]['e_old'] = np.array(data[f]['e_old'])
        data[f]['e_new'] = np.array(data[f]['e_new']).T
    return data


def fam_comp(d, mask=None, interval=True, comb='meanabs'):
    m = np.ones(len(d['ids']), bool) if mask is None else mask
    places = [p for p, k in zip(d['places'], m) if k]
    sd = SetData(places)
    mo = np.abs(d['e_old'][m])
    if comb == 'meanabs':
        ne = np.abs(d['e_new'][:, m]).mean(axis=0)
    elif comb == 'absmean':
        ne = np.abs(d['e_new'][:, m].mean(axis=0))
    else:
        ne = np.abs(d['e_new'][int(comb), m])
    r = dict(point=float(gain(A_point([sd], [ne]), A_point([sd], [mo]))), places=sd.P, views=int(m.sum()),
             A_net=float(A_point([sd], [ne])), A_moge=float(A_point([sd], [mo])))
    if interval:
        lo, lo_sd, hi, hi_sd = boot_interval([sd], [ne], [mo])
        r.update(lo=lo, lo_sd=lo_sd, hi=hi, hi_sd=hi_sd, n_seeds=10, B=1000)
    return r


def slope(data, fams, comb='mean', mode='weighted'):
    num = den = 0.0
    for f in fams:
        d = data[f]
        a = (d['e_new'].mean(axis=0) if comb == 'mean' else d['e_new'][comb]) - d['e_old']
        n = -d['e_old']
        sd = SetData(d['places'])
        if mode == 'weighted':
            w = sd.photo_w()
        elif mode == 'photo_unweighted':
            w = np.ones_like(a)
        else:
            a, n = sd.place_means(a), sd.place_means(n)
            w = np.ones_like(a)
        ac = a - np.sum(w * a) / np.sum(w)
        nc = n - np.sum(w * n) / np.sum(w)
        num += np.sum(w * ac * nc)
        den += np.sum(w * nc * nc)
    return float(num / den)


def main(argc, *argv):
    out = {}
    D = load()
    leaks = json.load(open(RA + 'results/r4_C1/leaks.json'))
    out['gate_places'] = {f: len(set(D[f]['places'])) for f in FAMS}
    out['n_families'] = len(D)
    out['families_with_one_gate_place'] = [f for f in FAMS if out['gate_places'][f] == 1]
    counted = [f for f in FAMS if out['gate_places'][f] > 1]
    out['counted_families'] = counted
    per = {}
    for f in FAMS:
        per[f] = fam_comp(D[f], interval=True)
    out['per_family'] = per
    out['count_better_counted'] = sum(per[f]['point'] > 0 for f in counted)
    out['count_better_all7'] = sum(per[f]['point'] > 0 for f in FAMS)
    # alternatives for seed combination
    alt = {}
    for comb in ['absmean', '0', '1', '2']:
        alt[comb] = {f: fam_comp(D[f], interval=False, comb=comb)['point'] for f in FAMS}
    out['alt_seed_comb'] = alt
    # both views alternative
    D01 = load(vs=(0, 1))
    out['alt_both_views'] = {f: fam_comp(D01[f], interval=False)['point'] for f in FAMS}
    # leaks removed: ARKitScenes poster views (frame ids), Argoverse 2 drives within 30 m
    poster = set(leaks['ARKitScenes_poster_views']['gate'])
    near = set(leaks['Argoverse2_within_30m']['gate'])
    out['n_poster_gate_frames'] = len(poster)
    out['n_poster_gate_frames_found_v0'] = int(sum(i in poster for i in D['ARKitScenes']['ids']))
    out['n_av2_near_drives'] = len(near)
    out['n_av2_gate_drives'] = len(set(D['Argoverse2']['scene']))
    out['n_av2_near_drives_in_gate'] = len(near & set(D['Argoverse2']['scene']))
    out['n_leaks_listed'] = len([k for k in leaks if k != 'source'])
    clean = dict(per)
    m_ark = np.array([i not in poster for i in D['ARKitScenes']['ids']])
    clean['ARKitScenes'] = fam_comp(D['ARKitScenes'], m_ark, interval=True)
    m_av2 = np.array([s not in near for s in D['Argoverse2']['scene']])
    clean['Argoverse2'] = fam_comp(D['Argoverse2'], m_av2, interval=True)
    out['clean'] = {f: clean[f] for f in ['ARKitScenes', 'Argoverse2']}
    out['count_better_counted_clean'] = sum(clean[f]['point'] > 0 for f in counted)
    # alternative: remove whole ARKitScenes homes that show a poster
    homes = set(s for i, s in zip(D['ARKitScenes']['ids'], D['ARKitScenes']['scene']) if i in poster)
    out['n_poster_homes'] = len(homes)
    m_home = np.array([s not in homes for s in D['ARKitScenes']['scene']])
    out['alt_clean_ARK_homes'] = fam_comp(D['ARKitScenes'], m_home, interval=True)
    # slope of correction at check places
    out['slope_gate'] = {
        'weighted_7fam': slope(D, FAMS),
        'weighted_6fam': slope(D, counted),
        'photo_unweighted_7fam': slope(D, FAMS, mode='photo_unweighted'),
        'place_level_7fam': slope(D, FAMS, mode='place_level'),
        'weighted_7fam_both_views': slope(D01, FAMS),
    }
    # stop places too (alternative population for 'held-out places')
    DS = load(role='stop')
    out['slope_stop_weighted_7fam'] = slope(DS, FAMS)
    json.dump(out, open(HERE + 'out_gate.json', 'w'), indent=1)
    print(json.dumps(out, indent=1)[:6000])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
