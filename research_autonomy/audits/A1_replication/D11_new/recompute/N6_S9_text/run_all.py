"""N6_S9_text: compute Table S8 words, leave-one-out, other feeding, over sets, X29d cells,
and the intervals of this group's rows. Usage: run_all.py part   (part = A or B)."""
import json
import sys
import time

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/'
                   'research_autonomy/audits/A1_replication/D11_new/recompute/N6_S9_text')
import numpy as np  # noqa: E402
from s9lib import (SETS, SIX, C0, MOGE, RERUN, Data, Engine, klass, t_interval)  # noqa: E402

OUT = ('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
       'audits/A1_replication/D11_new/recompute/N6_S9_text/')
MA, UK, FG, UD, DPH, DP = 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2', 'depthpro2_h', 'depthpro2'


def col(feed, cam, model, const=0.0):
    return (feed, cam, model, const)


def g(feed, cam, a, b, ca=0.0, cb=0.0):
    return ('gain', col(feed, cam, a, ca), col(feed, cam, b, cb))


def ch(cam, a, b, ca=0.0, cb=0.0):
    return ('change', (col('whole', cam, a, ca), col('whole', cam, b, cb)),
            (col('cut', cam, a, ca), col('cut', cam, b, cb)))


def build_rows(runs18):
    """Each row: dict(kind='int'|'claim'|'tuple', comps={name: comp}, stmt=statement word,
    other={...} comps on the other feeding or None, oversets=list of comps or None)."""
    R = {}
    R[1] = dict(kind='int', comps={'c': g('cut', 'U', MOGE, MOGE, C0, 0.0)}, stmt='ahead',
                other={'c': g('whole', 'U', MOGE, MOGE, C0, 0.0)})
    R[2] = dict(kind='int', comps={'c': g('cut', 'U', MOGE, MOGE, 'own', 0.0)}, stmt='ahead',
                other={'c': g('whole', 'U', MOGE, MOGE, 'own', 0.0)})
    R[3] = dict(kind='int', comps={'c': g('cut', 'K', MOGE, MOGE, C0, 0.0)}, stmt='behind',
                other={'c': g('whole', 'K', MOGE, MOGE, C0, 0.0)})
    R[4] = dict(kind='int', comps={'c': g('whole', 'K', MOGE, MOGE, C0, 0.0)}, stmt='behind',
                other={'c': g('cut', 'K', MOGE, MOGE, C0, 0.0)})
    R[5] = dict(kind='int', comps={'c': ch('K', MOGE, MOGE, C0, 0.0)}, stmt='ahead', other=None)
    R[6] = dict(kind='claim', comps={r: g('cut', 'U', r, MOGE) for r in runs18},
                stmt=frozenset([DPH, MA, UK, FG, DP]), other=None)
    R[7] = dict(kind='claim', comps={r: g('cut', 'U', r, MOGE, 0.0, C0) for r in runs18},
                stmt=frozenset([DPH, MA]), other=None)
    R[8] = dict(kind='claim', comps={r: g('cut', 'U', r, MOGE, 'own', 'own') for r in runs18 if r != UK},
                stmt=frozenset([DPH, MA]), other=None)
    R[9] = dict(kind='int', comps={'c': g('cut', 'U', UK, MOGE, 'own', 'own')}, stmt='not shown',
                other={'c': g('whole', 'U', UK, MOGE, 'own', 'own')})
    R[10] = dict(kind='claim', comps={r: g('cut', 'K', r, MOGE) for r in runs18}, stmt=frozenset(), other=None)
    R[11] = dict(kind='int', comps={'c': g('cut', 'K', DPH, MOGE)}, stmt='not shown', other=None)
    R[12] = dict(kind='claim', comps={m: g('whole', 'U', m, MOGE) for m in (MA, UK, FG)}, stmt=frozenset([MA]),
                 other={m: g('cut', 'U', m, MOGE) for m in (MA, UK, FG)})
    for r, m, st in ((13, MA, 'ahead'), (15, UK, 'not shown'), (16, FG, 'not shown'), (17, UD, 'behind')):
        R[r] = dict(kind='int', comps={'c': g('whole', 'U', m, MOGE)}, stmt=st,
                    other={'c': g('cut', 'U', m, MOGE)})
    R[14] = dict(kind='int', comps={'c': g('whole', 'U', MA, MOGE, 0.0, C0)}, stmt='ahead',
                 other={'c': g('cut', 'U', MA, MOGE, 0.0, C0)})
    R[18] = dict(kind='tuple', comps={m: g('whole', 'U', m, MOGE, 0.0, C0) for m in (UD, UK, FG)},
                 stmt=('behind', 'not shown', 'not shown'),
                 other={m: g('cut', 'U', m, MOGE, 0.0, C0) for m in (UD, UK, FG)})
    for r, m, st in ((19, MA, 'behind'), (20, UK, 'not shown'), (21, FG, 'behind'), (22, UD, 'behind')):
        R[r] = dict(kind='int', comps={'c': ch('U', m, MOGE)}, stmt=st, other=None)
    R[23] = dict(kind='claim', comps={m: g('whole', 'K', m, MOGE) for m in RERUN}, stmt=frozenset(),
                 other={m: g('cut', 'K', m, MOGE) for m in RERUN})
    return R


def word(kind, classes):
    if kind == 'int':
        return classes['c']
    if kind == 'claim':
        return frozenset(k for k, v in classes.items() if v == 'ahead')
    return tuple(classes[m] for m in (UD, UK, FG))


def ci(x, lev=95):
    a = (100 - lev) / 2
    lo, hi = np.percentile(x, [a, 100 - a])
    return float(lo), float(hi)


def eval_row(en, row, D, sets, which='comps'):
    cls, vals = {}, {}
    for name, c in row[which].items():
        x = en.comp(c, D, sets)
        lo, hi = ci(x)
        cls[name] = klass(lo, hi)
        vals[name] = (lo, hi)
    return word(row['kind'], cls), cls, vals


def jw(w):
    if isinstance(w, frozenset):
        return sorted(w)
    if isinstance(w, tuple):
        return list(w)
    return w


def part_a():
    t0 = time.time()
    d = Data()
    en = Engine(d)
    R = build_rows(d.runs18)
    D0 = d.draws('data', 0, 1)
    DB = d.draws('rules', 20261223, 10000)
    res = {'places': dict(zip(SETS, d.P.tolist())), 'runs18': d.runs18, 'rows': {}}
    for r in sorted(R):
        row = R[r]
        out = {}
        w, cls, vals = eval_row(en, row, DB, SETS)
        pts = {n: float(en.comp(c, D0, SETS)[0]) for n, c in row['comps'].items()}
        out['base_word'] = jw(w)
        out['stmt'] = jw(row['stmt'])
        out['base_eq_stmt'] = (w == row['stmt'])
        out['classes'] = cls
        out['points'] = pts
        out['ci95'] = vals
        # leave one out
        loo = {}
        for s in SETS:
            sets = [x for x in SETS if x != s]
            w2, cls2, vals2 = eval_row(en, row, DB, sets)
            pts2 = {n: float(en.comp(c, D0, sets)[0]) for n, c in row['comps'].items()}
            loo[s] = {'word': jw(w2), 'changes': w2 != row['stmt'], 'changes_vs_base': w2 != w,
                      'classes': cls2, 'points': pts2, 'ci95': vals2}
        out['loo'] = loo
        out['loo_changing_sets'] = [s for s in SETS if loo[s]['changes']]
        out['loo_changing_sets_vs_base'] = [s for s in SETS if loo[s]['changes_vs_base']]
        # other feeding
        if row['other'] is not None:
            w3, cls3, vals3 = eval_row(en, row, DB, SETS, which='other')
            pts3 = {n: float(en.comp(c, D0, SETS)[0]) for n, c in row['other'].items()}
            out['other'] = {'word': jw(w3), 'same_as_stmt': w3 == row['stmt'], 'same_as_base': w3 == w,
                            'classes': cls3, 'points': pts3, 'ci95': vals3}
        # over sets: per-set gains on the data, t interval, 6 df
        ov = {}
        for n, c in row['comps'].items():
            if c[0] != 'gain':
                continue
            pg = en.per_set(c, D0)
            m, lo, hi = t_interval(pg)
            ov[n] = {'per_set': dict(zip(SETS, pg.tolist())), 'mean': m, 'lo': lo, 'hi': hi,
                     'class': klass(lo, hi)}
        out['oversets'] = ov
        res['rows'][r] = out
        print('row', r, 'word', jw(w), 'stmt', jw(row['stmt']), 'loo', out['loo_changing_sets'],
              round(time.time() - t0, 1), flush=True)
    # ---- X29d cells (36 / 32)
    cells = []
    seen = set()

    def add(label, c, sets):
        key = (c, tuple(sets))
        if key in seen:
            return
        seen.add(key)
        cells.append((label, c, sets))
    for r in d.runs18:
        add('L01 %s' % r, g('cut', 'U', r, MOGE), SETS)
    for r in d.runs18:
        add('L02 %s' % r, g('cut', 'U', r, MOGE, 0.0, C0), SETS)
    for r in d.runs18:
        add('L03 %s' % r, g('cut', 'K', r, MOGE), SETS)
    for r in d.runs18:
        add('L13 %s' % r, g('cut', 'U', r, MOGE, 'own', 'own'), SETS)
    add('L04', g('cut', 'U', MOGE, MOGE, C0, 0.0), SETS)
    add('L05', g('cut', 'U', MOGE, MOGE, 'own', 0.0), SETS)
    add('L06', g('cut', 'K', MOGE, MOGE, C0, 0.0), SETS)
    add('L07', g('whole', 'K', MOGE, MOGE, C0, 0.0), SETS)
    for m in (MA, UK, FG):
        add('L08 %s' % m, g('whole', 'U', m, MOGE), SETS)
    add('L21', g('whole', 'U', UD, MOGE), SETS)
    add('L16', g('whole', 'U', MA, MOGE, 0.0, C0), SETS)
    for m in (UD, UK, FG):
        add('L22 %s' % m, g('whole', 'U', m, MOGE, 0.0, C0), SETS)
    for m in RERUN:
        add('L11 %s' % m, g('whole', 'K', m, MOGE), SETS)
    add('L18', ch('U', FG, MOGE), SETS)
    add('L20', ch('U', UK, MOGE), SETS)
    add('L23', ch('K', MOGE, MOGE, C0, 0.0), SETS)
    add('L24', ch('U', UD, MOGE), SETS)
    add('L25', ch('U', MA, MOGE), SETS)
    nbase = len(cells)
    wo = lambda s: [x for x in SETS if x != s]  # noqa: E731
    add('L07 w/o HAMMER', g('whole', 'K', MOGE, MOGE, C0, 0.0), wo('HAMMER'))
    add('L16 w/o DDAD', g('whole', 'U', MA, MOGE, 0.0, C0), wo('DDAD'))
    add('L16 w/o KITTI', g('whole', 'U', MA, MOGE, 0.0, C0), wo('KITTI'))
    add('L21 w/o DIODE', g('whole', 'U', UD, MOGE), wo('DIODE'))
    add('L14 w/o HAMMER', g('cut', 'K', DPH, MOGE), wo('HAMMER'))
    add('L23 w/o KITTI', ch('K', MOGE, MOGE, C0, 0.0), wo('KITTI'))
    add('L05 w/o DIODE', g('cut', 'U', MOGE, MOGE, 'own', 0.0), wo('DIODE'))
    for m in (UK, FG, DP):
        add('L01 %s w/o KITTI' % m, g('cut', 'U', m, MOGE), wo('KITTI'))
    cres = []
    for label, c, sets in cells:
        x = en.comp(c, DB, sets)
        lo, hi = ci(x, 95)
        lo9, hi9 = ci(x, 90)
        p = float(en.comp(c, D0, sets)[0])
        cres.append({'cell': label, 'point': p, 'ci95': [lo, hi], 'ci90': [lo9, hi9], 'class': klass(lo, hi),
                     'within5': bool(lo9 > -5 and hi9 < 5)})
    ns = [c for c in cres if c['class'] == 'not shown']
    res['x29d'] = {'n_cells': len(cres), 'n_base_comparisons': nbase, 'n_not_shown': len(ns),
                   'n_not_shown_open': sum(1 for c in ns if not c['within5']),
                   'within5_list': [c['cell'] for c in ns if c['within5']], 'cells': cres}
    print('x29d', len(cres), nbase, len(ns), res['x29d']['n_not_shown_open'], res['x29d']['within5_list'], flush=True)
    # ---- intervals of this group's rows: 10 independent seeds x B = 1000
    vals = {
        'M704.2': (R[1]['comps']['c'], SETS, 95), 'M705.2': (R[2]['comps']['c'], SETS, 95),
        'M706.2': (R[3]['comps']['c'], SETS, 95), 'M707.2': (R[4]['comps']['c'], SETS, 95),
        'M707.4': (R[4]['comps']['c'], wo('HAMMER'), 95), 'M699.9': (R[4]['comps']['c'], wo('HAMMER'), 90),
        'M708.4': (R[5]['comps']['c'], SETS, 95), 'M708.5': (R[5]['comps']['c'], wo('KITTI'), 95),
        'M711.2': (R[7]['comps'][FG], wo('ETH3D'), 95), 'M711.3': (R[7]['comps'][DPH], wo('KITTI'), 95),
        'M713.2': (R[9]['comps']['c'], SETS, 95), 'M714.2': (R[10]['comps'][DPH], wo('KITTI'), 95),
        'M715.2': (R[11]['comps']['c'], SETS, 95), 'M718.2': (R[13]['comps']['c'], SETS, 95),
        'M699.11': (R[20]['comps']['c'], SETS, 90),
    }
    seeds = list(range(9001, 9011))
    Ds = [d.draws('mine', s, 1000) for s in seeds]
    iv = {}
    for k, (c, sets, lev) in vals.items():
        los, his = [], []
        for D in Ds:
            lo, hi = ci(en.comp(c, D, sets), lev)
            los.append(lo)
            his.append(hi)
        lb, hb = ci(en.comp(c, DB, sets), lev)
        iv[k] = {'point': float(en.comp(c, D0, sets)[0]), 'lo': float(np.mean(los)), 'hi': float(np.mean(his)),
                 'lo_sd': float(np.std(los, ddof=1)), 'hi_sd': float(np.std(his, ddof=1)), 'n_seeds': len(seeds),
                 'B': 1000, 'level': lev, 'rules_seed_10000': [lb, hb]}
        print(k, iv[k], flush=True)
    res['intervals'] = iv
    with open(OUT + 'partA.json', 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    print('done', round(time.time() - t0, 1), 's')


def x29d_cells(d):
    cells = []
    seen = set()

    def add(label, c, sets):
        key = (c, tuple(sets))
        if key in seen:
            return
        seen.add(key)
        cells.append((label, c, sets))
    wo = lambda s: [x for x in SETS if x != s]  # noqa: E731
    for r in d.runs18:
        add('L01 %s' % r, g('cut', 'U', r, MOGE), SETS)
    for r in d.runs18:
        add('L02 %s' % r, g('cut', 'U', r, MOGE, 0.0, C0), SETS)
    for r in d.runs18:
        add('L03 %s' % r, g('cut', 'K', r, MOGE), SETS)
    for r in d.runs18:
        add('L13 %s' % r, g('cut', 'U', r, MOGE, 'own', 'own'), SETS)
    add('L04', g('cut', 'U', MOGE, MOGE, C0, 0.0), SETS)
    add('L05', g('cut', 'U', MOGE, MOGE, 'own', 0.0), SETS)
    add('L06', g('cut', 'K', MOGE, MOGE, C0, 0.0), SETS)
    add('L07', g('whole', 'K', MOGE, MOGE, C0, 0.0), SETS)
    for m in (MA, UK, FG):
        add('L08 %s' % m, g('whole', 'U', m, MOGE), SETS)
    add('L21', g('whole', 'U', UD, MOGE), SETS)
    add('L16', g('whole', 'U', MA, MOGE, 0.0, C0), SETS)
    for m in (UD, UK, FG):
        add('L22 %s' % m, g('whole', 'U', m, MOGE, 0.0, C0), SETS)
    for m in RERUN:
        add('L11 %s' % m, g('whole', 'K', m, MOGE), SETS)
    add('L18', ch('U', FG, MOGE), SETS)
    add('L20', ch('U', UK, MOGE), SETS)
    add('L23', ch('K', MOGE, MOGE, C0, 0.0), SETS)
    add('L24', ch('U', UD, MOGE), SETS)
    add('L25', ch('U', MA, MOGE), SETS)
    add('L07 w/o HAMMER', g('whole', 'K', MOGE, MOGE, C0, 0.0), wo('HAMMER'))
    add('L16 w/o DDAD', g('whole', 'U', MA, MOGE, 0.0, C0), wo('DDAD'))
    add('L16 w/o KITTI', g('whole', 'U', MA, MOGE, 0.0, C0), wo('KITTI'))
    add('L21 w/o DIODE', g('whole', 'U', UD, MOGE), wo('DIODE'))
    add('L14 w/o HAMMER', g('cut', 'K', DPH, MOGE), wo('HAMMER'))
    add('L23 w/o KITTI', ch('K', MOGE, MOGE, C0, 0.0), wo('KITTI'))
    add('L05 w/o DIODE', g('cut', 'U', MOGE, MOGE, 'own', 0.0), wo('DIODE'))
    for m in (UK, FG, DP):
        add('L01 %s w/o KITTI' % m, g('cut', 'U', m, MOGE), wo('KITTI'))
    return cells


def part_b():
    """20 further sets of draws (rules scheme, seeds 1000..1019, 10,000 draws): word of every row,
    X29d cells, rows 6 and 7 without KITTI."""
    t0 = time.time()
    d = Data()
    R = build_rows(d.runs18)
    cells = x29d_cells(d)
    noK = [x for x in SETS if x != 'KITTI']
    res = {}
    for sd in range(1000, 1020):
        en = Engine(d)  # fresh cache per seed (memory)
        D = d.draws('rules', sd, 10000)
        res[sd] = {'rows': {}, 'cells': {}, 'noKITTI': {}}
        for r in sorted(R):
            w, cls, vals = eval_row(en, R[r], D, SETS)
            res[sd]['rows'][r] = {'word': jw(w), 'eq_stmt': w == R[r]['stmt'], 'classes': cls}
        for r in (6, 7):
            w, cls, vals = eval_row(en, R[r], D, noK)
            res[sd]['noKITTI'][r] = {'word': jw(w), 'ci95': {k: v for k, v in vals.items() if k in (DPH, MA)}}
        for label, c, sets in cells:
            x = en.comp(c, D, sets)
            lo, hi = ci(x, 95)
            lo9, hi9 = ci(x, 90)
            res[sd]['cells'][label] = [klass(lo, hi), bool(lo9 > -5 and hi9 < 5)]
        print('seed', sd, round(time.time() - t0, 1), 's', flush=True)
        with open(OUT + 'partB.json', 'w') as fh:
            json.dump(res, fh, indent=1)
    print('done', round(time.time() - t0, 1), 's')


def main(argc: int, *argv: str) -> int:
    if argc < 2 or argv[1] not in ('A', 'B'):
        print(__doc__)
        return 2
    part_a() if argv[1] == 'A' else part_b()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
