"""Blind recomputation of group G06_sec51_table1__b (audit A1).

Reads only raw per-unit records:
  experiments/R2/gate1_records/{zedd,rellis,rellis_nocomp,fiord}.jsonl.gz   (Table 1 sets, per photo and arm)
  results/dimed_errors/errors_44runs.npz                                    (published runs, seven benchmarks)
  results/x22/records.jsonl.gz                                              (own runs on whole photos; place labels)
  raw_ilab/g2/{eth3d,arkv,av2}/labels.jsonl   (copied read-only from iLab results/g2/*/labels.jsonl)
  raw_ilab/tumref*/<model>.jsonl              (copied read-only from iLab results/tumref, results/tumref_eval)
  experiments/X14_old_truth/answers/*.csv, experiments/X14_old_truth/result/key.json (S7 reader answers and key)
Writes rows.json next to this file.
"""
import csv
import gzip
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.environ['A1_WORK']
RAW = os.path.join(os.environ['A1_BUNDLE'], 'G06_sec51_table1__b', 'raw_ilab')
RA = os.path.join(os.environ['A1_ROOT'], 'research_autonomy')
SEEDS = list(range(10))
B = 1000
METHODS = ['linear', 'lower', 'higher', 'nearest', 'midpoint']


# ---------------------------------------------------------------- data structures
class SetData:
    """One data set: per-photo |e| (or e) for several models, and place labels."""

    def __init__(self, name, place_labels, values):
        # values: dict model -> np.array of per-photo e (signed)
        self.name = name
        labs = list(place_labels)
        uniq = sorted(set(labs))
        idx = {p: i for i, p in enumerate(uniq)}
        self.places = uniq
        self.pidx = np.array([idx[p] for p in labs])
        self.P = len(uniq)
        self.values = values
        self.n = len(labs)

    def place_tables(self, models, absval=True):
        M = len(models)
        S = np.zeros((self.P, M))
        C = np.bincount(self.pidx, minlength=self.P).astype(float)
        for j, m in enumerate(models):
            v = np.abs(self.values[m]) if absval else self.values[m]
            S[:, j] = np.bincount(self.pidx, weights=v, minlength=self.P)
        return S, C


def set_stat(S, C, weighting):
    if weighting == 'place':
        return (S / C[:, None]).mean(0)
    return S.sum(0) / C.sum()


def macro(sets, models, weighting='place'):
    """Mean |e| per model: photos equal within place (or within set), places equal, sets equal."""
    per = []
    for sd in sets:
        S, C = sd.place_tables(models)
        per.append(set_stat(S, C, weighting))
    return np.mean(per, axis=0), per


def boot_draws(sets, models, weighting, seed, B=B, boot_place_override=None):
    """Stratified place bootstrap. Returns (B x M) macro means. Same draw for every model.
    boot_place_override: dict set name -> list of labels to use as bootstrap units instead of places
    (only used with weighting='photo', where the point does not depend on places)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((B, len(models)))
    for sd in sets:
        if boot_place_override and sd.name in boot_place_override:
            sd2 = SetData(sd.name, boot_place_override[sd.name], sd.values)
        else:
            sd2 = sd
        S, C = sd2.place_tables(models)
        idx = rng.integers(0, sd2.P, size=(B, sd2.P))
        if weighting == 'place':
            PM = S / C[:, None]
            st = PM[idx].mean(1)
        else:
            st = S[idx].sum(1) / C[idx].sum(1)[:, None]
        out += st
    return out / len(sets)


def gain(m_model, m_ref):
    return 100.0 * (1.0 - m_model / m_ref)


def interval_over_seeds(sets, models, weighting, statfn, boot_place_override=None):
    los, his = [], []
    for s in SEEDS:
        D = boot_draws(sets, models, weighting, s, boot_place_override=boot_place_override)
        v = statfn(D)
        lo, hi = np.percentile(v, [2.5, 97.5])
        los.append(lo)
        his.append(hi)
    return dict(lo=float(np.mean(los)), hi=float(np.mean(his)), lo_sd=float(np.std(los, ddof=1)),
                hi_sd=float(np.std(his, ddof=1)), n_seeds=len(SEEDS), B=B)


def exact_single_set(sd, models, weighting, statfn):
    """All P^P ordered draws of places of one set, enumerated as multisets with multinomial weights."""
    S, C = sd.place_tables(models)
    P = sd.P
    vals, wts = [], []
    logfP = math.lgamma(P + 1)
    for comb in itertools.combinations_with_replacement(range(P), P):
        cnt = np.bincount(comb, minlength=P)
        w = math.exp(logfP - sum(math.lgamma(c + 1) for c in cnt))
        w = round(w)
        if weighting == 'place':
            st = (cnt[:, None] * (S / C[:, None])).sum(0) / P
        else:
            st = (cnt[:, None] * S).sum(0) / (cnt * C).sum()
        vals.append(statfn(st[None, :])[0])
        wts.append(w)
    vals = np.array(vals)
    wts = np.array(wts, dtype=np.int64)
    assert wts.sum() == P ** P, (wts.sum(), P ** P)
    order = np.argsort(vals, kind='stable')
    vals = vals[order]
    cum = np.cumsum(wts[order])
    N = int(cum[-1])

    def kth(k):  # k-th order statistic (0-based) of the full list of N values
        return vals[np.searchsorted(cum, k, side='right')]

    res = {}
    for q in (0.025, 0.975):
        h = (N - 1) * q
        lo_i, hi_i = math.floor(h), math.ceil(h)
        vlo, vhi = kth(lo_i), kth(hi_i)
        res[q] = dict(linear=float(vlo + (h - lo_i) * (vhi - vlo)), lower=float(vlo), higher=float(vhi),
                      nearest=float(kth(int(np.round(h)))), midpoint=float((vlo + vhi) / 2))
    return res[0.025], res[0.975], N


# ---------------------------------------------------------------- loaders
def load_gate1(fname):
    path = os.path.join(RA, 'experiments', 'R2', 'gate1_records', fname)
    recs = [json.loads(l) for l in gzip.open(path, 'rt')]
    arms = sorted(set(r['arm'] for r in recs))
    ids = sorted(set(r['id'] for r in recs))
    scene = {}
    val = {a: {} for a in arms}
    for r in recs:
        scene[r['id']] = r['scene']
        val[r['arm']][r['id']] = r['e_med']
    # only photos with every arm
    ids = [i for i in ids if all(i in val[a] for a in arms)]
    return ids, [scene[i] for i in ids], {a: np.array([val[a][i] for i in ids]) for a in arms}


def gate1_sets(rellis_file='rellis.jsonl.gz', rellis_units='block', fiord_drop=None):
    out = {}
    for name, f in (('ZEDD', 'zedd.jsonl.gz'), ('RELLIS-3D', rellis_file), ('FIORD', 'fiord.jsonl.gz')):
        ids, sc, vals = load_gate1(f)
        if name == 'RELLIS-3D' and rellis_units == 'drive':
            sc = [s.split('_b')[0] for s in sc]
        out[name] = SetData(name, sc, vals)
        out[name].ids = ids
    return out


def load_npz():
    z = np.load(os.path.join(RA, 'results', 'dimed_errors', 'errors_44runs.npz'), allow_pickle=False)
    return z['E'], [str(r) for r in z['runs']], z['ds'], z['pl'], z['fn']


def published_sets(models, place_mode='paper'):
    """place_mode 'paper': NYUv2 blocks of 8 photo numbers, DDAD blocks of 80 frame numbers (section 3.1),
    others as stored; 'photo_nyu_ddad_ibims': NYUv2, DDAD, iBims-1 photos as their own places (S5)."""
    E, runs, ds, pl, fn = load_npz()
    sets = {}
    for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']:
        m = ds == s
        f = fn[m]
        if place_mode == 'paper':
            if s == 'NYUv2':
                labs = [str(int(x) // 8) for x in f]
            elif s == 'DDAD':
                labs = [str(int(str(x).split('/')[1]) // 80) for x in f]
            else:
                labs = [str(x) for x in pl[m]]
        else:
            if s in ('NYUv2', 'DDAD', 'iBims-1'):
                labs = [str(x) for x in f]
            else:
                labs = [str(x) for x in pl[m]]
        vals = {mm: E[m, runs.index(mm)] for mm in models}
        sets[s] = SetData(s, labs, vals)
    return sets


def load_x22(cam):
    recs = [json.loads(l) for l in gzip.open(os.path.join(RA, 'results', 'x22', 'records.jsonl.gz'), 'rt')]
    out = {}
    for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']:
        rr = [r for r in recs if r['model'] == 'moge2' and r['frame'] == 'W' and r['cam'] == cam and r['set'] == s]
        ids = [r['id'] for r in rr]
        assert len(ids) == len(set(ids))
        out[s] = SetData(s, [r['place'] for r in rr], {'moge2': np.array([r['e'] for r in rr])})
    return out


def load_g2(name):
    path = os.path.join(RAW, 'g2', name, 'labels.jsonl')
    recs = [json.loads(l) for l in open(path)]
    arms = sorted(set(r['arm'] for r in recs))
    val = {a: {} for a in arms}
    scene, fam = {}, {}
    for r in recs:
        val[r['arm']][r['id']] = r['e_med']
        scene[r['id']] = r['scene']
        fam[r['id']] = r['family']
    ids = sorted(set(scene))
    ids = [i for i in ids if all(i in val[a] and val[a][i] is not None for a in arms)]
    return ids, scene, fam, {a: np.array([val[a][i] for i in ids]) for a in arms}


def load_tum(folder):
    models = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2']
    vals = {}
    for m in models:
        d = {}
        for l in open(os.path.join(RAW, folder, m + '.jsonl')):
            r = json.loads(l)
            if r['reg'] == 'U':
                assert r['id'] not in d
                d[r['id']] = r['e_med']
        vals[m] = d
    ids = sorted(set.intersection(*[set(v) for v in vals.values()]))
    allids = set().union(*[set(v) for v in vals.values()])
    return ids, len(allids), {m: np.array([vals[m][i] for i in ids]) for m in models}


# ---------------------------------------------------------------- rows
def main(argc, *argv):
    rows = {}
    extra = {}

    def put(rid, **kw):
        rows[rid] = kw

    # ===== Gate 1 (Table 1 sets)
    G = gate1_sets()
    Gn = gate1_sets(rellis_file='rellis_nocomp.jsonl.gz')
    Gd = gate1_sets(rellis_units='drive')
    three = [G['ZEDD'], G['RELLIS-3D'], G['FIORD']]
    three_n = [Gn['ZEDD'], Gn['RELLIS-3D'], Gn['FIORD']]
    three_d = [Gd['ZEDD'], Gd['RELLIS-3D'], Gd['FIORD']]
    two = [G['ZEDD'], G['FIORD']]
    extra['gate1_counts'] = {k: dict(photos=v.n, places=v.P) for k, v in G.items()}
    extra['rellis_drives'] = dict(n=Gd['RELLIS-3D'].P, names=Gd['RELLIS-3D'].places,
                                  blocks_per_drive={d: sorted(set(s for s in G['RELLIS-3D'].places if s.startswith(d)))
                                                    for d in Gd['RELLIS-3D'].places})
    extra['gate1_arms'] = sorted(G['ZEDD'].values.keys())

    def gain_row(sets, model, ref, weighting='place', sign=1, boot_override=None):
        mm, per = macro(sets, [model, ref], weighting)
        pt = gain(mm[0], mm[1]) * sign
        st = (lambda D: sign * gain(D[:, 0], D[:, 1]))
        iv = interval_over_seeds(sets, [model, ref], weighting, st, boot_place_override=boot_override)
        if sign == -1:
            pass
        return dict(point=float(pt), M_model=float(mm[0]), M_ref=float(mm[1]),
                    per_set={sd.name: [float(x) for x in p] for sd, p in zip(sets, per)}, **iv)

    # Table 1 main and vs UniK3D-L
    r = gain_row(three, 'ensemble/U', 'metricanything_pointmap/U')
    put('L372.1', **r)
    rn = gain_row(three_n, 'ensemble/U', 'metricanything_pointmap/U')
    rd = gain_row(three_d, 'ensemble/U', 'metricanything_pointmap/U')
    rows['L372.1']['alt'] = {'rellis_nocomp': rn, 'rellis_drives_as_places': rd}
    r = gain_row(three, 'ensemble/U', 'unik3d/U')
    put('L372.2', **r)
    rows['L372.2']['alt'] = {'rellis_nocomp': gain_row(three_n, 'ensemble/U', 'unik3d/U'),
                             'rellis_drives_as_places': gain_row(three_d, 'ensemble/U', 'unik3d/U')}
    # single models of the five run on Table 1 sets (for "best single model")
    extra['table1_U_means'] = {a: float(macro(three, [a])[0][0]) for a in
                               ['metricanything_pointmap/U', 'foundationgeo/U', 'unidepth_v2/U', 'unik3d/U', 'moge2/U',
                                'ensemble/U']}

    # 5.5 camera on three later sets
    for rid, mdl in (('L293.1', 'unik3d/K'), ('L293.2', 'unidepth_v2/K')):
        put(rid, **gain_row(three, mdl, 'moge2/K'))
        rows[rid]['alt'] = {'rellis_nocomp': gain_row(three_n, mdl, 'moge2/K'),
                            'rellis_drives_as_places': gain_row(three_d, mdl, 'moge2/K')}
    for rid, mdl in (('L293.5', 'unik3d/K'), ('L293.6', 'unidepth_v2/K')):
        put(rid, **gain_row(two, mdl, 'moge2/K'))
    put('L293.3', point=float(macro([G['RELLIS-3D']], ['moge2/U'])[0][0]),
        alt={'rellis_nocomp': float(macro([Gn['RELLIS-3D']], ['moge2/U'])[0][0]),
             'photos_equal': float(macro([G['RELLIS-3D']], ['moge2/U'], 'photo')[0][0])})
    put('L293.4', point=float(macro([G['RELLIS-3D']], ['moge2/K'])[0][0]),
        alt={'rellis_nocomp': float(macro([Gn['RELLIS-3D']], ['moge2/K'])[0][0]),
             'photos_equal': float(macro([G['RELLIS-3D']], ['moge2/K'], 'photo')[0][0])})
    n_ahead = sum(1 for rid in ('L293.5', 'L293.6') if rows[rid]['lo'] > 0)
    put('L293.w1', point=n_ahead)
    # FIORD alone, both true camera
    fi = {}
    for mdl in ('unik3d/K', 'unidepth_v2/K'):
        mm, _ = macro([G['FIORD']], [mdl, 'moge2/K'])
        st = (lambda D: gain(D[:, 0], D[:, 1]))
        lo, hi, N = exact_single_set(G['FIORD'], [mdl, 'moge2/K'], 'place', st)
        iv = interval_over_seeds([G['FIORD']], [mdl, 'moge2/K'], 'place', st)
        fi[mdl] = dict(point=float(gain(mm[0], mm[1])), exact_lo=lo, exact_hi=hi, N=N, boot=iv)
    put('L293.w2', point=sum(1 for v in fi.values() if v['point'] < 0),
        interval_below_0_count_exact_linear=sum(1 for v in fi.values() if v['exact_hi']['linear'] < 0),
        interval_below_0_count_boot=sum(1 for v in fi.values() if v['boot']['hi'] < 0), detail=fi)

    # S2: Table 1 sets, true camera vs unknown for the average of four, printed as % worse
    r = gain_row(three, 'ensemble/K', 'ensemble/U', sign=-1)
    # with sign -1, percentile of the negated gain gives the "worse" interval directly
    put('L463.8', **r)
    rows['L463.8']['alt'] = {'rellis_nocomp': gain_row(three_n, 'ensemble/K', 'ensemble/U', sign=-1),
                             'rellis_drives_as_places': gain_row(three_d, 'ensemble/K', 'ensemble/U', sign=-1)}
    # per-set changes, to see where the loss comes from (description only)
    extra['L463.8_per_set_worse_pct'] = {sd.name: float(-gain(*macro([sd], ['ensemble/K', 'ensemble/U'])[0]))
                                         for sd in three}
    # FIORD view count
    put('L356.3', point=G['FIORD'].n)

    # ===== Published runs (seven benchmarks), MoGe-2
    PS = published_sets(['moge2', 'moge2_withK'])
    seven = [PS[s] for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']]
    six = [PS[s] for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']]
    extra['published_place_counts'] = {sd.name: sd.P for sd in seven}
    PSph = published_sets(['moge2', 'moge2_withK'], place_mode='photo_nyu_ddad_ibims')
    seven_ph = [PSph[s] for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']]
    six_ph = [x for x in seven_ph if x.name != 'DIODE']
    put('L461.2', point=float(macro(seven, ['moge2_withK'])[0][0]),
        alt={'nyu_ddad_photos_as_places': float(macro(seven_ph, ['moge2_withK'])[0][0]),
             'photos_equal_within_set': float(macro(seven, ['moge2_withK'], 'photo')[0][0])})
    extra['moge2_published_U_7sets_places'] = float(macro(seven, ['moge2'])[0][0])
    extra['moge2_published_U_7sets_photos'] = float(macro(seven, ['moge2'], 'photo')[0][0])
    put('L461.5', point=float(macro(six, ['moge2'])[0][0]),
        alt={'nyu_ddad_photos_as_places': float(macro(six_ph, ['moge2'])[0][0])})
    put('L461.6', point=float(macro(six, ['moge2_withK'])[0][0]),
        alt={'nyu_ddad_photos_as_places': float(macro(six_ph, ['moge2_withK'])[0][0])})
    put('L461.7', point=float(macro([PS['DIODE']], ['moge2'])[0][0]),
        alt={'photos_equal': float(macro([PS['DIODE']], ['moge2'], 'photo')[0][0])})
    put('L461.8', point=float(macro([PS['DIODE']], ['moge2_withK'])[0][0]),
        alt={'photos_equal': float(macro([PS['DIODE']], ['moge2_withK'], 'photo')[0][0])})

    # Own MoGe-2 run on whole photos (X22), DIODE published
    for rid, cam, pub in (('L461.3', 'U', 'moge2'), ('L461.4', 'K', 'moge2_withK')):
        X = load_x22(cam)
        sets = [X[s] for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']]
        dio = SetData('DIODE', PS['DIODE'].places and [PS['DIODE'].places[i] for i in PS['DIODE'].pidx],
                      {'moge2': PS['DIODE'].values[pub]})
        put(rid, point=float(macro(sets + [dio], ['moge2'])[0][0]),
            places={sd.name: sd.P for sd in sets + [dio]},
            alt={'six_sets_without_DIODE': float(macro(sets, ['moge2'])[0][0]),
                 'photos_equal_within_set': float(macro(sets + [dio], ['moge2'], 'photo')[0][0])})

    # Average of five (published), photos equal within set; intervals with NYUv2/DDAD/iBims photos as places
    five_U = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']
    five_K = [m + '_withK' for m in five_U]
    E, runs, ds, pl, fn = load_npz()
    for cam, five in (('U', five_U), ('K', five_K)):
        ps = published_sets(five, place_mode='photo_nyu_ddad_ibims')
        for sd in ps.values():
            sd.values['avg5'] = np.mean([sd.values[m] for m in five], axis=0)
        for rid_sets, rid in (((('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER')), {'U': 'L463.1', 'K': 'L463.2'}[cam]),
                              ((('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER')), {'U': 'L463.4', 'K': 'L463.3'}[cam])):
            sets = [ps[s] for s in rid_sets]
            r = gain_row(sets, 'avg5', five[0], weighting='photo')
            # alternative: interval with section 3.1 places (NYUv2/DDAD blocks), same photo-equal point
            ps2 = published_sets(five, place_mode='paper')
            ov = {s: [ps2[s].places[i] for i in ps2[s].pidx] for s in ('NYUv2', 'DDAD')}
            st = (lambda D: gain(D[:, 0], D[:, 1]))
            iv_blocks = interval_over_seeds(sets, ['avg5', five[0]], 'photo', st, boot_place_override=ov)
            # alternative: places equal (section 3.1 places)
            sets_pl = [ps2[s] for s in rid_sets]
            for sd in sets_pl:
                sd.values['avg5'] = np.mean([sd.values[m] for m in five], axis=0)
            mm_pl, _ = macro(sets_pl, ['avg5', five[0]], 'place')
            r['alt'] = {'interval_with_nyu_ddad_blocks': iv_blocks,
                        'places_equal_point': float(gain(mm_pl[0], mm_pl[1]))}
            put(rid, **r)
    rows['L512.1'] = dict(point=rows['L463.2']['point'], same_as='L463.2')

    # ===== Gate 2 (uncut photos): true camera vs unknown for the average of four
    for rid, name in (('L463.5', 'eth3d'), ('L463.6', 'arkv'), ('L463.7', 'av2')):
        ids, scene, fam, vals = load_g2(name)
        sd = SetData(name, [scene[i] for i in ids], vals)
        mm, _ = macro([sd], ['K ensemble', 'L1'])
        st = (lambda D: gain(D[:, 0], D[:, 1]))
        iv = interval_over_seeds([sd], ['K ensemble', 'L1'], 'place', st)
        r = dict(point=float(gain(mm[0], mm[1])), M_K=float(mm[0]), M_U=float(mm[1]), photos=len(ids), places=sd.P, **iv)
        alt = {}
        if name == 'eth3d':
            lo, hi, N = exact_single_set(sd, ['K ensemble', 'L1'], 'place', st)
            alt['exact_all_draws'] = dict(lo=lo, hi=hi, N=N)
            fams = sorted(set(fam.values()))
            fsets = [SetData(f, [scene[i] for i in ids if fam[i] == f],
                             {a: vals[a][[k for k, i in enumerate(ids) if fam[i] == f]] for a in vals}) for f in fams]
            mmf, _ = macro(fsets, ['K ensemble', 'L1'])
            alt['indoor_outdoor_as_two_sets_equal'] = dict(point=float(gain(mmf[0], mmf[1])),
                                                           **interval_over_seeds(fsets, ['K ensemble', 'L1'], 'place', st))
            put('L463.w1', point=sd.P, scenes=sd.places)
        mmp, _ = macro([sd], ['K ensemble', 'L1'], 'photo')
        alt['photos_equal'] = float(gain(mmp[0], mmp[1]))
        r['alt'] = alt
        put(rid, **r)

    # ===== TUM-Ref
    for rid, folder in (('L592.4', 'tumref'), ('L592.5', 'tumref_eval')):
        ids, nall, vals = load_tum(folder)
        four = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
        avg = np.mean([vals[m] for m in four], axis=0)
        M_avg = float(np.mean(np.abs(avg)))
        M_ma = float(np.mean(np.abs(vals['metricanything_pointmap'])))
        put(rid, point=float(gain(M_avg, M_ma)), M_avg=M_avg, M_MA=M_ma, photos=len(ids), photos_any=nall)
        if folder == 'tumref':
            put('L590.7', point=len(ids), photos_any=nall)

    # ===== S7 readers (FIORD)
    key = json.load(open(os.path.join(RA, 'experiments', 'X14_old_truth', 'result', 'key.json')))
    ans = {}
    for rd, col in (('a', 'r1'), ('b', 'r2')):
        d = {}
        for i in range(1, 6):
            for rr in csv.DictReader(open(os.path.join(RA, 'experiments', 'X14_old_truth', 'answers', '%s%d.csv' % (rd, i)))):
                d[rr['number']] = rr
        ans[col] = d
    # sanity: made-up exact pictures
    fiord = []
    for k in key:
        if k['set'] != 'FIORD':
            continue
        a1 = ans['r1'][k['r1']]
        a2 = ans['r2'][k['r2']]
        fiord.append(dict(id=k['id'], role=k['role'], fault=k['fault'], A=[a1['verdict'], a1['side'], a1['size'], a1['where']],
                          B=[a2['verdict'], a2['side'], a2['size'], a2['where']]))
    extra['fiord_s7'] = fiord
    # also for checking: RELLIS-3D real photos called wrong by both
    rel_both = []
    for k in key:
        if k['set'] == 'RELLIS-3D' and k['role'] == 'real':
            a1 = ans['r1'][k['r1']]
            a2 = ans['r2'][k['r2']]
            if a1['verdict'] == 'wrong' and a2['verdict'] == 'wrong':
                rel_both.append(k['id'])
    extra['rellis_real_wrong_by_both'] = rel_both
    extra['made_up_check'] = [(k['role'], ans['r1'][k['r1']]['verdict'], ans['r2'][k['r2']]['verdict'])
                              for k in key if k['set'] == 'made-up']

    json.dump(dict(rows=rows, extra=extra), open(os.path.join(HERE, 'rows.json'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
