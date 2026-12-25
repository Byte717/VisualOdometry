"""Two lines (MoGe: MoGe-2, MetricAnything; Uni: UniDepthV2-L, UniK3D-L).

1. c_place per benchmark, unknown camera, cut photos (published runs, npz); mean over the seven,
   95% t interval (6 df), 95% t prediction interval for one more benchmark, number positive.
2. The same on whole photos (own runs, x22 frame W, camera U; DIODE from npz because the loader
   changes nothing there).
3. True camera: RMSE over places of the two-line average against the better line (chosen again in
   every draw), ten sets (seven from npz *_withK, three from gate1 records arm /K).
   Exact intervals for sets with <= 10 places (all n^n redraws).
4. RELLIS-3D: MoGe-2 true camera / unknown camera mean |e|.
5. Fixed average of four (gate1 'ensemble/U') over MetricAnything on ZEDD and FIORD only.
"""
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods')
from common import (load_npz, load_x22, load_gate1, SETS7, SetData, draw_counts, t_interval,  # noqa: E402
                    c_place, c_coef, multisets, exact_percentiles)

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N1_front_methods/lines.json'
MOGE = ['moge2', 'metricanything_pointmap']
UNI = ['unidepth_v2', 'unik3d']
N_SEEDS = 10
B = 1000


def lines_from_npz(E, runs, sets, rows, s, suffix=''):
    ri = {r: i for i, r in enumerate(runs)}
    sd = sets[s]
    a = np.mean([sd.pm(E[rows[s], ri[m + suffix]][:, None])[:, 0] for m in MOGE], 0)
    b = np.mean([sd.pm(E[rows[s], ri[m + suffix]][:, None])[:, 0] for m in UNI], 0)
    return a, b


def lines_from_records(recs, models, getmodel, getplace, getid, gete):
    by = defaultdict(dict)
    places = {}
    for r in recs:
        m = getmodel(r)
        if m in models:
            by[m][getid(r)] = gete(r)
            places[getid(r)] = getplace(r)
    ids = sorted(places)
    for m in models:
        assert len(by[m]) == len(ids), (m, len(by[m]), len(ids))
    sd = SetData('x', [places[i] for i in ids])
    X = np.array([[by[m][i] for m in models] for i in ids])
    P = sd.pm(X)
    return P, sd


def better_line_stat(C, a, b, n):
    """C: (B x n) counts; returns gain % of the average over the better line, per draw"""
    avg = (a + b) / 2
    ra = np.sqrt(C @ (a * a) / n)
    rb = np.sqrt(C @ (b * b) / n)
    rv = np.sqrt(C @ (avg * avg) / n)
    return 100 * (1 - rv / np.minimum(ra, rb))


def main(argc, *argv):
    E, runs, sets, rows, fn = load_npz()
    res = {}
    # 1. c_place cut, unknown camera
    cp = {}
    cc = {}
    for s in SETS7:
        a, b = lines_from_npz(E, runs, sets, rows, s)
        cp[s] = float(c_place(a, b))
        cc[s] = float(c_coef(a, b))
    v = np.array([cp[s] for s in SETS7])
    m, lo, hi = t_interval(v)
    _, plo, phi = t_interval(v, pred=True)
    res['cplace_cut'] = {'per_set': cp, 'c_per_set': cc, 'mean': m, 't_lo': lo, 't_hi': hi,
                         'pred_lo': plo, 'pred_hi': phi, 'n_positive': int((v > 0).sum())}
    # 2. whole photos
    X = load_x22()
    cpw = {}
    nplw = {}
    for s in SETS7:
        if s == 'DIODE':
            a, b = lines_from_npz(E, runs, sets, rows, s)
            nplw[s] = int(sets[s].n_pl)
        else:
            recs = [r for r in X if r['set'] == s and r['frame'] == 'W' and r['cam'] == 'U']
            P, sd = lines_from_records(recs, MOGE + UNI, lambda r: r['model'], lambda r: r['place'],
                                       lambda r: r['id'], lambda r: r['e'])
            a = P[:, :2].mean(1)
            b = P[:, 2:].mean(1)
            nplw[s] = int(sd.n_pl)
        cpw[s] = float(c_place(a, b))
    v = np.array([cpw[s] for s in SETS7])
    m, lo, hi = t_interval(v)
    _, plo, phi = t_interval(v, pred=True)
    res['cplace_whole'] = {'per_set': cpw, 'places': nplw, 'mean': m, 't_lo': lo, 't_hi': hi,
                           'pred_lo': plo, 'pred_hi': phi, 'n_positive': int((v > 0).sum())}

    # 3. true camera, average of two lines vs better line
    G = {'ZEDD': load_gate1('zedd'), 'RELLIS-3D': load_gate1('rellis'), 'FIORD': load_gate1('fiord')}
    lineK = {}
    for s in SETS7:
        lineK[s] = lines_from_npz(E, runs, sets, rows, s, '_withK')
    for s, recs in G.items():
        P, sd = lines_from_records(recs, [m + '/K' for m in MOGE + UNI], lambda r: r['arm'],
                                   lambda r: r['scene'], lambda r: r['id'], lambda r: r['e_med'])
        lineK[s] = (P[:, :2].mean(1), P[:, 2:].mean(1))
    bl = {}
    for s, (a, b) in lineK.items():
        n = len(a)
        pt = float(better_line_stat(np.ones((1, n)), a, b, n)[0])
        d = {'n_places': n, 'point': pt}
        if n <= 10:
            Cm, mult = multisets(n)
            vals = better_line_stat(Cm, a, b, n)
            d['exact'] = True
            d['lo_alts'] = exact_percentiles(vals, mult, 0.025)
            d['hi_alts'] = exact_percentiles(vals, mult, 0.975)
            d['lo'] = d['lo_alts']['linear']
            d['hi'] = d['hi_alts']['linear']
        else:
            los, his = [], []
            for seed in range(N_SEEDS):
                rng = np.random.default_rng(7000 + seed)
                C = draw_counts(rng, n, B)
                g = better_line_stat(C, a, b, n)
                l, h = np.percentile(g, [2.5, 97.5])
                los.append(l)
                his.append(h)
            d.update({'exact': False, 'lo': float(np.mean(los)), 'hi': float(np.mean(his)),
                      'lo_sd': float(np.std(los, ddof=1)), 'hi_sd': float(np.std(his, ddof=1)),
                      'n_seeds': N_SEEDS, 'B': B})
        bl[s] = d
    res['better_line_trueK'] = bl
    res['better_line_trueK_count_clear'] = int(sum(1 for d in bl.values() if d['lo'] > 0))

    # 4. RELLIS-3D MoGe-2 with / without camera
    rr = G['RELLIS-3D']
    P, sd = lines_from_records(rr, ['moge2/U', 'moge2/K'], lambda r: r['arm'], lambda r: r['scene'],
                               lambda r: r['id'], lambda r: abs(r['e_med']))
    mu, mk = P.mean(0)
    res['rellis_moge2'] = {'U': float(mu), 'K': float(mk), 'ratio_K_over_U': float(mk / mu),
                           'places': int(sd.n_pl), 'drives': sorted(set(k.split('_')[0] for k in sd.keys))}

    # 5. average of four over MetricAnything, ZEDD + FIORD
    arms = ['ensemble/U', 'metricanything_pointmap/U']
    parts = {}
    for s in ['ZEDD', 'FIORD']:
        P, sd = lines_from_records(G[s], arms, lambda r: r['arm'], lambda r: r['scene'],
                                   lambda r: r['id'], lambda r: abs(r['e_med']))
        parts[s] = P
    M = np.array([parts[s].mean(0) for s in parts])  # sets x 2
    pt = 100 * (1 - M[:, 0].mean() / M[:, 1].mean())
    los, his = [], []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(9000 + seed)
        Ms = []
        for s in parts:
            n = parts[s].shape[0]
            C = draw_counts(rng, n, B)
            Ms.append(C @ parts[s] / n)
        Ms = np.mean(Ms, 0)
        g = 100 * (1 - Ms[:, 0] / Ms[:, 1])
        l, h = np.percentile(g, [2.5, 97.5])
        los.append(l)
        his.append(h)
    res['avg4_without_rellis'] = {'point': pt, 'lo': float(np.mean(los)), 'hi': float(np.mean(his)),
                                  'lo_sd': float(np.std(los, ddof=1)), 'hi_sd': float(np.std(his, ddof=1)),
                                  'n_seeds': N_SEEDS, 'B': B,
                                  'per_set_M': {s: parts[s].mean(0).tolist() for s in parts},
                                  'places': {s: parts[s].shape[0] for s in parts}}
    # photo / place / model counts of the later sets
    cnt = {}
    for s, recs in G.items():
        cnt[s] = {'photos': len(set(r['id'] for r in recs)), 'places': len(set(r['scene'] for r in recs)),
                  'models_run': sorted(set(r['arm'].split('/')[0] for r in recs if r['arm'].split('/')[0] in
                                           ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')))}
    res['later_sets'] = cnt
    res['later_sets_all_arms'] = {s: sorted(set(r['arm'] for r in recs)) for s, recs in G.items()}
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
