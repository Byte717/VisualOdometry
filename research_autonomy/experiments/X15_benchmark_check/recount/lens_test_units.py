"""Small tests with hand-made answers; needs no photo."""
import threads  # noqa
import sys
import numpy as np
import cv2
import geo
import judge
import matching
import pairs as pm


def pix(az, el, a0, e0, fx, fy):
    """a far point at azimuth az, elevation el seen by a camera turned to a0, looking up e0. Spherical formulas only."""
    d = np.radians(az - a0); el = np.radians(el); e0 = np.radians(e0)
    ahead = np.sin(e0) * np.sin(el) + np.cos(e0) * np.cos(el) * np.cos(d)
    right = np.cos(el) * np.sin(d); up = np.cos(e0) * np.sin(el) - np.sin(e0) * np.cos(el) * np.cos(d)
    return np.c_[512 + fx * right / ahead, 384 - fy * up / ahead], ahead


def points(rng, a1, e1, a2, e2, fx, fy, n=20000):
    az = a1 + rng.uniform(-60, 60, n); el = e1 + rng.uniform(-50, 50, n)
    ok = np.abs(el) < 89
    p1, d1 = pix(az[ok], el[ok], a1, e1, fx, fy); p2, d2 = pix(az[ok], el[ok], a2, e2, fx, fy)
    ins = lambda p, d: (d > 0) & (p[:, 0] > 0) & (p[:, 0] < 1023) & (p[:, 1] > 0) & (p[:, 1] < 767)
    k = ins(p1, d1) & ins(p2, d2)
    return p1[k], p2[k]


def main(argc, *argv):
    rng = np.random.default_rng(1); n = 0
    # 1 geometry: exact points, right candidate at s=1 has miss 0, free fit gives f and the turn
    for c in ('L887', 'L1321'):
        fx, fy = geo.CANDS[c]
        for a2, e1, e2 in ((20, 10, 10), (-20, -30, -30), (0, -10, 10), (0, 30, 10), (10, 0, -10), (30, 20, 20), (20, 0, 0)):
            p1, p2 = points(rng, 0, e1, a2, e2, fx, fy); assert len(p1) > 100
            m = geo.miss(c, p1, p2, a2, e1, e2, 1.0)[0]; s, b = geo.best_s(c, p1, p2, a2, e1, e2)
            assert m < 1e-8 and abs(s - 1) < 2e-4 and b < .05, (c, a2, e1, e2, m, s, b)
            w = geo.miss(c, p1, p2, -a2, -e1, -e2, 1.0)[0]; assert w > 50 or (a2 == 0 and e1 == e2)
            n += 1
    for f in (700., 886.81, 1100., 1321.4, 1600.):
        for a2, e1, e2, t in ((20, 0, 0, 20), (20, 25, 25, None), (0, -10, 10, 20), (0, 10, -10, 20), (-28.5, 0, 0, 28.5)):
            p1, p2 = points(rng, 0, e1, a2, e2, f, f, 100000)
            assert len(p1) >= 500, (f, a2, len(p1))
            H, _ = cv2.findHomography(p1, p2, 0); ff, tt, cost = geo.free_fit(p1, p2, H)
            if t is None:       # turn about the slanted vertical axis is still a turn by 20 degrees
                t = 20
            assert abs(ff / f - 1) < 1e-5 and abs(tt - t) < 1e-4, (f, ff, tt)
            q2 = p2 + rng.normal(0, .5, p2.shape); bad = rng.random(len(p2)) < .1; q2[bad] += rng.uniform(-3, 3, (bad.sum(), 2))
            ff, tt, _ = geo.free_fit(p1, q2, H); assert abs(ff / f - 1) < .03 and abs(tt - t) < .6, (f, ff, tt, len(p1))
            n += 1
    # scaled lens: s comes back
    for k in (.6, .957, 1.018, 1.7):
        p1, p2 = points(rng, 0, 10, 20, 10, 886.81 * k, 927.06 * k); s, b = geo.best_s('L887', p1, p2, 20, 10, 10)
        assert abs(s / k - 1) < 3e-4 and b < .05, (k, s, b); n += 1
    # EVEN: turning right 20 degrees moves the picture 341.34 px to the left, looking up 20 moves it down
    p1 = rng.uniform(0, 700, (500, 2)); p2 = p1 + [-341.34, 0]
    assert geo.miss('EVEN', p1, p2, 20, 5, 5, 1.)[0] < 1e-9 and abs(geo.best_s('EVEN', p1, p2, 20, 5, 5)[0] - 1) < 1e-4
    p2 = p1 + [0, 341.34 * 1.1]; assert abs(geo.best_s('EVEN', p1, p2, 0, -10, 10)[0] - 1.1) < 2e-4
    # known offset: miss is the median distance
    p1, p2 = points(rng, 0, 0, 20, 0, 1321.38, 1321.74); assert abs(geo.miss('L1321', p1, p2 + [3, 4], 20, 0, 0, 1.)[0] - 5) < 1e-9
    n += 3
    # 2 ratio and two-way test on tiny descriptors
    base = rng.integers(0, 200, (50, 128)).astype(np.uint8); i, j = matching.two_way(base, base[::-1]); assert (j == 49 - i).all() and len(i) == 50
    dup = np.vstack([base, base[:5]]); i, j = matching.two_way(base, dup); assert set(i) == set(range(5, 50)); n += 2
    a, b = rng.integers(0, 255, (300, 128)).astype(np.uint8), rng.integers(0, 255, (400, 128)).astype(np.uint8)
    b[:80] = np.clip(a[:80].astype(int) + rng.integers(-40, 41, (80, 128)), 0, 255)
    F = np.sqrt(((a[:, None].astype(float) - b[None]) ** 2).sum(-1)); e = []
    for x in range(300):
        o = np.argsort(F[x])
        if F[x, o[0]] < .75 * F[x, o[1]] and F[:, o[0]].argmin() == x:
            e.append((x, o[0]))
    i, j = matching.two_way(a, b); assert list(zip(i, j)) == e and len(e) >= 60; n += 1
    # 3 usable-pair rules
    assert matching.match(None, (p1, base))['reason'] == 'photo missing'
    fa = lambda p, d: (p, d)
    P = np.c_[rng.uniform(0, 1023, 50), rng.uniform(0, 767, 50)]
    assert matching.match(fa(P, base), fa(P + [5, 3], base))['reason'] == ''
    assert matching.match(fa(P[:49], base[:49]), fa(P[:49] + [5, 3], base[:49]))['reason'] == 'fewer than 50 points'
    S = np.c_[rng.uniform(0, 250, 50), rng.uniform(0, 250, 50)]
    assert matching.match(fa(S, base), fa(S + [5, 3], base))['reason'] == 'fewer than 6 cells'
    big = rng.integers(0, 200, (160, 128)).astype(np.uint8); P = np.c_[rng.uniform(0, 1023, 160), rng.uniform(0, 767, 160)]
    Q = P + [5, 3]; Q[55:] = np.c_[rng.uniform(0, 1023, 105), rng.uniform(0, 767, 105)]
    assert matching.match(fa(P, big), fa(Q, big))['reason'] == 'under 40% of the matches'; n += 5
    # 4 marks on hand-made numbers
    def rows(ns, nt, sc, good=1.0, ff=1321., tt=20., stated=1.0):
        o = []
        for k, m in (('side', ns), ('tilt', nt)):
            for q in range(m):
                g = q < round(good * m)
                o.append(dict(kind=k, scene=str(q % sc), f=ff, turn=tt, L1321=dict(s=1.0 if g else 1.2, best=.5, stated=stated), L887=dict(s=1.5, best=2., stated=100.), EVEN=dict(s=1.3, best=9., stated=80.)))
        return o
    V = judge.verdict
    assert V(rows(80, 40, 6))['answer'] == 'L1321'
    assert V(rows(69, 30, 6))['answer'] == 'open' and V(rows(70, 30, 6))['answer'] == 'L1321' and V(rows(90, 29, 6))['answer'] == 'open'
    assert V(rows(80, 40, 3))['answer'] == 'open' and V(rows(80, 40, 4))['answer'] == 'L1321'
    assert V(rows(100, 100, 6, .9))['answer'] == 'L1321' and V(rows(100, 100, 6, .89))['answer'] == 'open'
    assert V(rows(100, 100, 6, ff=1100.))['answer'] == 'open' and V(rows(100, 100, 6, tt=21.1))['answer'] == 'open'
    assert V(rows(100, 100, 6, stated=3.5))['answer'].startswith('L1321, within 5%')
    r = rows(100, 100, 6)
    for q in r[:21]:
        q['EVEN']['stated'] = 0.5
    assert V(r)['answer'] == 'open' and abs(V(r)['cands']['L1321']['beats'] - .895) < 1e-9
    r = rows(200, 40, 6)
    for q in r[200:209]:
        q['L1321']['s'] = 1.06
    assert V(r)['answer'] == 'open' and V(r)['cands']['L1321']['marks'][1] is False      # 96% over all, 77.5% of the tilt pairs
    n += 13
    # 5 pairs
    N = ['00019_00183_indoors_350_010', '00019_00183_indoors_010_010', '00019_00183_indoors_010_030', '00019_00184_indoors_030_030', '00019_00183_indoors_000_020']
    g = [(p['kind'], p['a'][-7:], p['b'][-7:]) for p in pm.make_pairs(N)]
    assert sorted(g) == sorted([('side', '350_010', '010_010'), ('tilt', '010_010', '010_030'), ('diag10', '350_010', '000_020'), ('diag10', '000_020', '010_010'), ('diag10', '000_020', '010_030')]), g
    # 6 signs are found from exact points
    for st, sv, lv in ((1, 1, 20), (-1, 1, 30), (1, -1, 0), (-1, -1, 50)):
        prs, tab = [], []
        for c1, kind in ((0, 'side'), (20, 'side'), (40, 'side'), (10, 'side'), (0, 'tilt'), (20, 'tilt'), (30, 'tilt')):
            c2 = c1 + 20 * (kind == 'tilt'); dt = 20 * (kind == 'side')
            p1, p2 = points(rng, 0, sv * (c1 - lv), st * dt, sv * (c2 - lv), 886.81, 927.06)
            pr = dict(kind=kind, dturn=dt, c1=c1, c2=c2); prs.append(pr)
            tab.append({'L887': {k: geo.best_s('L887', p1, p2, *k) for k in judge.option_keys('L887', pr)}})
        ch, b, tied, rest = judge.choose_signs('L887', prs, tab); assert ch == (st, sv, lv) and len(tied) == 1 and b < .1 < rest[0][0], (ch, b, tied, rest)
        n += 1
    assert np.allclose(judge.scene_range([dict(scene=str(i), v=3.) for i in range(6)], lambda r: r['v']), 3)
    print('all', n + 2, 'groups of unit tests passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
