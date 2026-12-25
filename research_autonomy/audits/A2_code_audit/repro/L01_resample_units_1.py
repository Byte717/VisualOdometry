"""L01_resample_units candidate 1: RELLIS-3D places in Table 4 and 5.3 are 20 blocks of time (4 per drive) inside 5 published drives.
(a) ORIGINAL: code/paper_numbers.py part 1, replayed with its own generator (rng 20261223, 4,000 draws per set, sets in order, U then K),
    so the RELLIS-3D rows must equal code/paper_numbers.out.txt.
(b) The same statistics with the 5 drives as the resampling unit, exact over all 126 multisets of drives:
    (b-i)  blocks kept as the points of c and c_place, each block weighted by how often its drive is drawn (as PN2 B7 / PN3 E redraw drives);
    (b-ii) drive means as the places (section 3.1's counting if a place is a drive: photos equal within the place).
(c) PN2 B9 (one member left out, unknown camera) under (b-i) and (b-ii).
usage: py.sh L01_resample_units_1.py [unpacked DIMED results/main folder]"""
import gzip
import json
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, f'{RA}/code'); import paper_numbers as P; import paper_numbers_2 as P2
    pub = argv[1] if argc > 1 else '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'; np.seterr(all='ignore')
    nm = ['c_place', 'rank', 'c', 'cut pooled', 'better line']; order_idx = [1, 2, 0, 3, 4]
    f = lambda v, lo, hi, n=2: f'{P.t(v, n) if n == 2 else f"{v:.1f}"} [{P.t(lo, n) if n == 2 else f"{lo:.1f}"}, {P.t(hi, n) if n == 2 else f"{hi:.1f}"}]'
    g = np.random.default_rng(20261223); X0 = {}
    print('(a) ORIGINAL code/paper_numbers.py part 1, RELLIS-3D row (c_place | rank | c | cut pooled | better line)')
    for arm in 'UK':
        T = P.table(pub, arm, sum(P.LINES, ()))
        for s, G in T.items():
            X = np.array([[p[:, :2].mean(), p[:, 2:].mean()] for p in G]); v = P.two_lines(X); d = np.nanpercentile([P.two_lines(X[g.integers(len(X), size=len(X))]) for _ in range(4000)], [2.5, 97.5], 0)
            if s == 'RELLIS-3D':
                X0[arm] = X; print(f'  {P.CAM if hasattr(P, "CAM") else arm} ({len(X)}): '+' | '.join(f(v[i], d[0][i], d[1][i], 2 if i < 3 else 1) for i in order_idx))
    print('  stored code/paper_numbers.out.txt: U .35 [-.15, .84] | .46 [-.11, .87] | -.24 [-.47, -.04] | 38.2 [30.6, 48.3] | -25.2 [-101.7, 18.6]')
    print('                                     K .62 [.31, .84] | .68 [.32, .89] | .73 [.69, .76] | 7.1 [6.1, 8.2] | -63.3 [-72.6, -56.0]')

    block = {r['id']: r['scene'] for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/rellis.jsonl.gz', 'rt'))}
    order = list(dict.fromkeys(block[i] for i in sorted(block))); drv = [o.split('_')[0] for o in order]; ud = sorted(set(drv)); di = np.array([ud.index(x) for x in drv])
    Wd, p = P2.every(len(ud)); Wb = Wd[:, di]/np.bincount(di)[di]
    print(f'\n(b) DRIVES AS THE UNIT: {len(order)} blocks, {len(ud)} drives, blocks per drive {np.bincount(di).tolist()}; exact over {len(p)} multisets')
    for arm in 'UK':
        T = P2.table(pub, arm, [P.M2, P.MA, P.UD, P.UK], ['RELLIS-3D']); X = P2.pair(T)['RELLIS-3D']; assert len(X) == len(order) and np.allclose(X, X0[arm])
        v = P.two_lines(X); da = P2.ends(P2.lines(X, Wb), p); Xd = np.array([X[di == k].mean(0) for k in range(len(ud))]); vb = P.two_lines(Xd); db = P2.ends(P2.lines(Xd, Wd), p)
        print(f'  {arm} (b-i)  blocks kept, drives drawn: '+' | '.join(f(v[i], da[0][i], da[1][i], 2 if i < 3 else 1) for i in order_idx))
        print(f'  {arm} (b-ii) drive means as places:     '+' | '.join(f(vb[i], db[0][i], db[1][i], 2 if i < 3 else 1) for i in order_idx))
    print('\n(c) PN2 B9, unknown camera, c_place: 20 blocks (stored) | (b-i) | (b-ii)')
    T = P2.table(pub, 'U', [P.M2, P.MA, P.UD, P.UK], ['RELLIS-3D'])
    stored = {'all four models': '.35 [-.13, .83]', 'without MoGe-2': '.35 [-.16, .85]', 'without MetricAnything': '.34 [-.09, .77]', 'without UniDepthV2-L': '.42 [-.08, .84]', 'without UniK3D-L': '.23 [-.19, .71]'}
    V = {'all four models': ((0, 1), (2, 3)), 'without MoGe-2': ((1,), (2, 3)), 'without MetricAnything': ((0,), (2, 3)), 'without UniDepthV2-L': ((0, 1), (3,)), 'without UniK3D-L': ((0, 1), (2,))}
    for n, (a, b) in V.items():
        X = P2.pair(T, a, b)['RELLIS-3D']; v = P.two_lines(X); da = P2.ends(P2.lines(X, Wb), p); Xd = np.array([X[di == k].mean(0) for k in range(len(ud))]); vb = P.two_lines(Xd); db = P2.ends(P2.lines(Xd, Wd), p)
        print(f'  {n}: {stored[n]} | {f(v[1], da[0][1], da[1][1])} | {f(vb[1], db[0][1], db[1][1])}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
