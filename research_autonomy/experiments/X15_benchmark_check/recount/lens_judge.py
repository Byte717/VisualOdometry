"""A4 signs and A5 marks, from per-pair numbers."""
import collections
import itertools
import numpy as np
import geo


def option_keys(cand, pr):
    """all (turn sign, elevation1, elevation2) that any sign choice can ask for"""
    ks = set()
    for st, sv, lv in itertools.product((1, -1), (1, -1), geo.LEVELS):
        ks.add(key(cand, pr, (st, sv, lv)))
    return sorted(ks)


def key(cand, pr, ch):
    """reduced to what matters, so equal cases are computed once"""
    st, sv, lv = ch
    t = st * pr['dturn']; e1 = sv * (pr['c1'] - lv); e2 = sv * (pr['c2'] - lv)
    if cand == 'EVEN' or t == 0:
        return (t, 0, e2 - e1)
    return (t, e1, e2)


def choose_signs(cand, prs, table):
    """prs: usable 675-pairs; table[i][cand][key] = (s, miss)"""
    rows = []
    for ch in itertools.product((1, -1), (1, -1), geo.LEVELS):
        v = {'side': [], 'tilt': []}
        for i, p in enumerate(prs):
            v[p['kind']].append(table[i][cand][key(cand, p, ch)][1])
        md = [np.median(v[k]) if v[k] else 0.0 for k in ('side', 'tilt')]
        rows.append((float(md[0] + md[1]), ch))
    b = min(r[0] for r in rows)
    tied = [r[1] for r in rows if r[0] == b]
    rest = sorted(r for r in rows if r[0] > b)
    return tied[0], b, tied, rest[:2]


def med(x):
    x = np.asarray(x, float)
    return float(np.median(x)) if len(x) else float('nan')


def verdict(rows):
    """rows: usable deciding pairs: kind, scene, f, turn, and per cand dict(s, best, stated)"""
    R = {k: [r for r in rows if r['kind'] == k] for k in ('side', 'tilt')}
    n = len(rows); ns, nt = len(R['side']), len(R['tilt']); nsc = len({r['scene'] for r in rows})
    m1 = n >= 100 and ns >= 30 and nt >= 30 and nsc >= 4
    ffx, ffy = med([r['f'] for r in R['side']]), med([r['f'] for r in R['tilt']])
    ts, tt = med([r['turn'] for r in R['side']]), med([r['turn'] for r in R['tilt']])
    out = dict(usable=n, side=ns, tilt=nt, scenes=nsc, free_fx=ffx, free_fy=ffy, turn_side=ts, turn_tilt=tt, cands={})
    winners = []
    for c in geo.CANDS:
        near = lambda q: float(np.mean([0.95 <= r[c]['s'] <= 1.05 for r in q])) if q else float('nan')
        o = [x for x in geo.CANDS if x != c]
        beats = float(np.mean([all(r[c]['stated'] < r[x]['stated'] for x in o) for r in rows])) if rows else float('nan')
        q = dict(near_all=near(rows), near_side=near(R['side']), near_tilt=near(R['tilt']), beats=beats)
        for k in ('side', 'tilt'):
            for a in ('s', 'best', 'stated'):
                q[f'{a}_{k}'] = med([r[c][a] for r in R[k]])
        m2 = q['near_all'] >= .9 and q['near_side'] >= .8 and q['near_tilt'] >= .8
        m3 = q['best_side'] <= 3 and q['best_tilt'] <= 3 and beats >= .9
        if geo.CANDS[c] is None:
            m4 = None
        else:
            fx, fy = geo.CANDS[c]
            m4 = bool(abs(ffx / fx - 1) <= .1 and abs(ffy / fy - 1) <= .1 and abs(ts - 20) <= 1 and abs(tt - 20) <= 1)
        q['marks'] = [bool(m1), bool(m2), bool(m3), m4]
        q['win'] = bool(m1 and m2 and m3 and m4 is not False)
        q['exact'] = bool(q['stated_side'] <= 3 and q['stated_tilt'] <= 3)
        if q['win']:
            winners.append(c)
        out['cands'][c] = q
    if len(winners) == 1:
        w = winners[0]
        out['answer'] = w if out['cands'][w]['exact'] else f'{w}, within 5%; the photos themselves give fx {ffx:.1f} and fy {ffy:.1f}'
    else:
        out['answer'] = 'open'
    out['winners'] = winners
    return out


def scene_range(rows, get, draws=10000, seed=20261224):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['scene']].append(get(r))
    sc = [np.asarray(by[k], float) for k in sorted(by)]
    if not sc:
        return [float('nan')] * 2
    rng = np.random.default_rng(seed)
    v = [np.median(np.concatenate([sc[i] for i in rng.integers(0, len(sc), len(sc))])) for _ in range(draws)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]
