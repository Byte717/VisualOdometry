import itertools
import os
import sys
import tempfile
import numpy as np
from scipy import stats
import gapcalc as g

REAL = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz'


def near(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


def t1_range():
    """equal-size places: exact v = population var of place means / S, so u = s^2/S (plain t interval)."""
    rng = np.random.default_rng(1)
    data = {}
    for h, S in (('KITTI', 12), ('NYUv2', 30), ('DDAD', 5)):
        data[h] = (rng.normal(0, .3, (S * 4, 8)), np.repeat(np.arange(S), 4))
    sums = {h: g.place_sums(*v) for h, v in data.items()}
    W = {h: g.draw_counts(len(sums[h][0]), [5, n], 200000) for n, h in enumerate(data)}
    r = g.ranges(sums, g.THREE, W)
    for q, (i, j) in enumerate(g.PAIRS):
        us, S_ = [], []
        for h, (e, pl) in data.items():
            d = (np.abs(e[:, i]) - np.abs(e[:, j])).reshape(-1, 4).mean(1)
            us.append(d.var(ddof=1) / len(d) / 9)
            S_.append(len(d))
        us, S_ = np.array(us), np.array(S_)
        df = us.sum() ** 2 / (us ** 2 / (S_ - 1)).sum()
        H = stats.t.ppf(.975, df) * np.sqrt(us.sum())
        assert abs(r['H'][q] / H - 1) < .01, (r['H'][q], H)
        near(r['D'][q], np.mean([(np.abs(e[:, i]) - np.abs(e[:, j])).mean() for e, _ in data.values()]), 1e-12)
        assert abs(r['H28'][q] / (stats.t.ppf(1 - .025 / 28, df) * np.sqrt(us.sum())) - 1) < .02
    print('t1 plain t interval reproduced (within 1%)')
    # unequal places, all 4^4 = 256 redraws listed by hand
    n = np.array([1., 5., 2., 9.])
    s = np.abs(rng.normal(size=(4, 8))) * n[:, None]
    allw = np.array([[c.count(k) for k in range(4)] for c in itertools.product(range(4), repeat=4)], float)
    ex = g.pair_vars(n, s, allw)
    mc = g.pair_vars(n, s, g.draw_counts(4, 3, 200000))
    assert np.abs(mc / ex - 1).max() < .02
    hand = np.var([sum(s[k, 0] - s[k, 1] for k in c) / sum(n[k] for k in c) for c in itertools.product(range(4), repeat=4)])
    near(ex[0], hand, 1e-12)
    print('t1b unequal places: listed redraws and random redraws agree (within 2%)')


def t2_factor():
    """constant errors: a at +0.10, b at -0.20 -> tie at delta = -0.05 when the set is alone."""
    o = np.ones(6)
    d = {h: (np.stack([.10 * o, -.20 * o] + [o] * 6, 1), None) for h in g.SEVEN}
    r = g.part_c(d, ['KITTI'], (0, 1), -.10, {'KITTI': .01})
    near(r['least_wrong_factor']['KITTI'], 100 * (np.exp(.05) - 1))
    assert r['direction']['KITTI'] == 'k<1' and not r['flips'] and r['unknown_x'] is None
    # three sets, D = -0.1; one set alone can change D by at most (0.3+0.1)/3 = .1333: needs 2*t/3 = .1 -> t = .15
    r = g.part_c(d, g.THREE, (0, 1), -.10, {'KITTI': .01, 'NYUv2': .035})
    near(r['least_wrong_factor']['DDAD'], 100 * (np.exp(.15) - 1))
    near(r['unknown_x'], 100 * (np.exp(.15) - 1), 1e-7)
    near(r['D_left_known_together'], .1 - 2 * (np.log(1.01) + np.log(1.035)) / 3)
    assert not r['known_together']
    # b far away on the same side: a .1, b .5 -> tie at +0.3; a wins nothing beyond ln2 when b=1.5 (tie .8)
    d = {'KITTI': (np.stack([.1 * o, .5 * o] + [o] * 6, 1), None)}
    r = g.part_c(d, ['KITTI'], (0, 1), -.4, {'KITTI': .01})
    near(r['least_wrong_factor']['KITTI'], 100 * (np.exp(.3) - 1))
    assert r['direction']['KITTI'] == 'k>1'
    d = {'KITTI': (np.stack([.1 * o, 1.5 * o] + [o] * 6, 1), None)}
    assert g.part_c(d, ['KITTI'], (0, 1), -1.4, {})['least_wrong_factor']['KITTI'] is None
    # flips only together: sets KITTI 1%, NYUv2 3.5%: D just above what both can do, and just below
    lim = 2 * (np.log(1.01) + np.log(1.035)) / 3
    for add, want in ((1e-6, False), (-1e-6, True)):
        D = -(lim + add)                       # b = -(0.1 - 3D/...) chosen so that the mean difference is D
        e = {h: (np.stack([.1 * o, -(.1 - D) * o] + [o] * 6, 1), None) for h in g.THREE}
        r = g.part_c(e, g.THREE, (0, 1), D, {'KITTI': .01, 'NYUv2': .035})
        assert r['known_together'] is want and r['flips'] is want and not r['single_flips']
    # tie exactly at the edge counts as a flip
    D = -2 * np.log(1.035)
    e = {'NYUv2': (np.stack([.5 * o, -(.5 - D) * o] + [o] * 6, 1), None)}
    print('   edge case left:', g.part_c(e, ['NYUv2'], (0, 1), D, {'NYUv2': .035})['D_left_known_together'])
    # the worst point may lie inside the doubt, not at its edge: a = 0 for all, b spread
    rng = np.random.default_rng(2)
    for trial in range(200):
        k = int(rng.integers(1, 4))
        sets = g.THREE[:k]
        e = {h: (rng.normal(rng.normal(0, .1, 8), .15, (15, 8)), None) for h in sets}
        D = float(np.mean([np.abs(e[h][0][:, 0]).mean() - np.abs(e[h][0][:, 1]).mean() for h in sets]))
        kn = {'KITTI': .01, 'NYUv2': .035}
        r = g.part_c(e, sets, (0, 1), D, kn)
        fine = np.linspace(0, g.LN2, 20001)
        for h in sets:
            best = []
            for s in (1, -1):
                f = np.sign(D) * (D + (g.diff(*e[h][0][:, :2].T, s * fine) - g.diff(*e[h][0][:, :2].T, 0)) / k)
                w = np.where(f <= 0)[0]
                if len(w):
                    best.append(fine[w[0]])
            v = r['least_wrong_factor'][h]
            if v is None:
                assert not best
            else:
                t = np.log1p(v / 100)
                assert best and -1e-9 <= min(best) - t <= fine[1] + 1e-9, (min(best), t)
        left = abs(D)
        for h in sets:
            if h in kn:
                t = np.linspace(-np.log1p(kn[h]), np.log1p(kn[h]), 4001)
                f = np.sign(D) * g.diff(*e[h][0][:, :2].T, t)
                left += (f.min() - f[2000]) / k
        near(left, r['D_left_known_together'], 2e-5)
        if 'DDAD' in sets and r['unknown_x'] is not None and r['least_wrong_factor']['DDAD'] is not None:
            near(r['unknown_x'], r['least_wrong_factor']['DDAD'], 1e-6)   # only one unknown set: same number
    print('t2 wrong factors: hand cases, edge of a doubt, 200 random cases against a fine grid')


def t3_verdict():
    def mk(vis, D, sv, s28):
        return dict(visible=np.array(vis, float), D=np.array(D, float), survives=np.array(sv, bool), survives28=np.array(s28, bool))
    one = [1] + [0] * 27
    neg = [-1.] * 28
    A = mk([4] * 14 + [20] * 14, neg, one, one)
    assert g.verdict(A, A, {0: False}, {0: False})[0] == 'HOLD'
    assert g.verdict(A, A, {0: True}, {0: False})[0] == 'IN BETWEEN'
    B = mk([4] * 14 + [20] * 14, neg, one, [0] * 28)
    assert g.verdict(A, B, {0: False}, {0: False})[0] == 'IN BETWEEN'
    C = mk([4] * 14 + [20] * 14, [1.] * 28, one, one)
    assert g.verdict(A, C, {0: False}, {0: False})[0] == 'IN BETWEEN'
    A2 = mk([4] * 13 + [20] * 15, neg, one, one)
    assert g.verdict(A2, A2, {0: False}, {0: False})[0] == 'NOT SUPPORTED'
    assert g.verdict(A2, A, {0: False}, {0: False})[0] == 'IN BETWEEN'
    X = mk([5.0] * 14 + [20] * 14, neg, one, one)
    assert g.verdict(X, X, {0: False}, {0: False})[0] == 'IN BETWEEN'
    X = mk([10.0] * 14 + [9.9] * 13 + [11], neg, one, one)
    assert g.verdict(X, X, {0: False}, {0: False})[0] == 'NOT SUPPORTED'
    N = mk([4] * 28, neg, [0] * 28, [0] * 28)
    assert g.verdict(N, N, {}, {})[0] == 'IN BETWEEN'
    print('t3 verdict: 9 hand cases')


def t4_whole():
    """real names, made-up values, one missing value; no real score is used."""
    z = np.load(REAL, allow_pickle=False)
    rng = np.random.default_rng(3)
    ds, fn = z['ds'], z['fn']
    runs = z['runs'].tolist()
    N = len(ds)
    e = rng.normal(0, .02, (N, 1)) + rng.normal(0, .001, (N, len(runs))) + .2       # all alike, e near +0.2
    e[:, runs.index('unik3d')] += .1                                                # clearly worse by 0.1
    i = int(np.where(ds == 'iBims-1')[0][17])
    e[i, runs.index('moge3')] = np.nan
    e[5, runs.index('metric3d_v2')] = np.nan                                        # not one of the eight: must not matter
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(__file__))) as d:
        p = os.path.join(d, 'fake.npz')
        np.savez(p, E=e, runs=z['runs'], ds=ds, pl=z['pl'], fn=fn)
        data, left = g.load(p, check_sha=False)
        fn2 = fn.astype('U90').copy()
        fn2[np.where(ds == 'ETH3D')[0][0]] = 'pipes/DSC_0001'
        np.savez(p, E=e, runs=z['runs'], ds=ds, pl=z['pl'], fn=fn2)
        try:
            g.load(p, check_sha=False)
            raise AssertionError('reserved name not caught')
        except SystemExit as x:
            assert 'reserved' in str(x)
    assert left == [('iBims-1', str(fn[i]), ['moge3'])], left
    assert len(data['iBims-1'][0]) == 99
    out, ver, R, sums, _ = g.whole(data, 77)
    assert len(sums['iBims-1'][0]) == 99
    for n, sets in (('seven', g.SEVEN), ('three', g.THREE)):
        for m in range(7):
            o = out[n][f'{g.MODELS[m]} - unik3d']
            assert o['survives28'] and abs(o['D'] + .1) < .002
            # a at .2, u at .3: tie at delta near +0.25 for one set alone: change 2t... reaches -.1*k -> set alone
            hand = None
            for h in sets:
                v = o['0.08']['least_wrong_factor'][h]
                if len(sets) == 3:       # change available from one set: from -.1 to +.1 = .2/3 < .1 -> none
                    assert v is None
            # all no-figure sets moved by t: change = 2(t-.2) per set for t in .2...3
            u = len([h for h in sets if h not in ('KITTI', 'NYUv2', 'DIODE')])
            t = .2 + .1 * len(sets) / u / 2
            x = o['0.08']['unknown_x']
            if t > .3:
                assert x is None
            else:
                assert abs(np.log1p(x / 100) - t) < .01, (x, t)
            assert not o['0.08']['flips']
        assert max(abs(out[n][k]['D']) for k in out[n] if 'unik3d' not in k) < 1e-3
    assert ver['0.04']['verdict'] == 'HOLD'
    assert {a for a, _ in ver['0.04']['both28']} >= {f'{m} - unik3d' for m in g.MODELS[:7]}
    print('t4 whole program with real names, one missing iBims-1 value, planted 0.1 gap; reserved name stops it')


def t5_null(reps=2000):
    """no true difference: real names and places, place effects + photo noise by model."""
    z = np.load(REAL, allow_pickle=False)
    ds = z['ds']
    place = np.array([g.place_of(d, f) for d, f in zip(ds.tolist(), z['fn'].tolist())])
    rng = np.random.default_rng(4)
    W = {h: g.draw_counts(g.N_PLACES[h], [9, n]) for n, h in enumerate(g.SEVEN)}
    idx, sc = {}, {}
    for h in g.SEVEN:
        idx[h] = np.unique(place[ds == h], return_inverse=True)[1]
    hit = {k: 0 for k in ('seven', 'three', 'seven28', 'three28')}
    any28 = {'seven': 0, 'three': 0}
    for _ in range(reps):
        sums = {}
        for h in g.SEVEN:
            S, N = g.N_PLACES[h], len(idx[h])
            e = rng.normal(0, .10, (S, 1))[idx[h]] + rng.normal(0, .08, (S, 8))[idx[h]] + rng.normal(0, .08, (N, 8))
            n = np.bincount(idx[h]).astype(float)
            a = np.abs(e)
            o = np.argsort(idx[h], kind='stable')
            s = np.add.reduceat(a[o], np.concatenate([[0], np.cumsum(n)[:-1]]).astype(int))
            sums[h] = (n, s)
        for k, sets in (('seven', g.SEVEN), ('three', g.THREE)):
            r = g.ranges(sums, sets, W)
            hit[k] += r['survives'].sum()
            hit[k + '28'] += r['survives28'].sum()
            any28[k] += r['survives28'].any()
    share = {k: v / reps / 28 for k, v in hit.items()}
    print('t5 no true difference,', reps, 'sets: share of pairs that survive', {k: round(float(v), 5) for k, v in share.items()},
          'share of sets with any 28-look survivor', {k: v / reps for k, v in any28.items()})
    assert .02 <= share['seven'] <= .08 and .02 <= share['three'] <= .08


def main(argc: int, *argv: str) -> int:
    if argc > 1 and argv[1] == 'null':
        t5_null(int(argv[2]) if argc > 2 else 2000)
    else:
        t1_range()
        t2_factor()
        t3_verdict()
        t4_whole()
    print('passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
