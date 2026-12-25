"""C03_pn2_B candidate 1: RELLIS-3D places are 20 blocks of time, not the 5 published drives (PN2 part B9, paper line 255).
usage: py.sh C03_pn2_B_1.py <folder of the unpacked published per-photo results>
(a) runs the original part B9 with its own seed and prints its RELLIS-3D lines (must equal code/paper_numbers_2.out.txt);
(b) the same five c / c_place values with whole drives redrawn, exact (126 compositions, blocks equal within a drive), as part B7 does for the gain;
(c) two other drive-aware schemes, to show how much the verdict hangs on the scheme: two-stage (drives, then blocks within each drawn drive, 10,000 draws)
    and leave-one-drive-out jackknife with a t(4) interval. Read-only; nothing outside this audit folder is written."""
import contextlib
import gzip
import io
import json
import os
import sys
import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'code'); sys.path.insert(0, os.path.abspath(CODE))
import paper_numbers as P  # noqa: E402
import paper_numbers_2 as Q  # noqa: E402

V = {'both members': ((0, 1), (2, 3)), 'without MoGe-2': ((1,), (2, 3)), 'without MetricAnything': ((0,), (2, 3)), 'without UniDepthV2-L': ((0, 1), (3,)), 'without UniK3D-L': ((0, 1), (2,))}
f2 = lambda x: P.t(x, 2)


def main(argc: int, *argv: str) -> int:
    pub = argv[1]; np.seterr(all='ignore')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): Q.B9(pub, np.random.default_rng(Q.SEED))
    out = [l for l in buf.getvalue().splitlines() if l.startswith('RELLIS-3D')]; stored = open(os.path.join(CODE, 'paper_numbers_2.out.txt')).read()
    print('(a) ORIGINAL part B9, RELLIS-3D lines (20 blocks of time as places, 10,000 multinomial draws):')
    for l in out: print('   ', l, '| in stored .out.txt:', l in stored)
    T = Q.table(pub, 'U', [P.M2, P.MA, P.UD, P.UK], Q.TEN)['RELLIS-3D']
    block = {r['id']: r['scene'] for r in map(json.loads, gzip.open(f'{Q.ROOT}/experiments/R2/gate1_records/rellis.jsonl.gz', 'rt'))}; order = list(dict.fromkeys(block[i] for i in sorted(block)))
    assert len(order) == len(T) and [len(p) for p in T] == [list(block.values()).count(o) for o in order], "block order"
    drv = np.array([o.split('_')[0] for o in order]); D = sorted(set(drv.tolist())); nb = np.array([np.sum(drv == d) for d in D]); print(f'\n{len(order)} blocks from {len(D)} drives {D}, blocks per drive {nb.tolist()}')
    W5, p = Q.every(len(D)); Wx = np.array([[w[D.index(d)]/np.sum(drv == d) for d in drv] for w in W5])
    g = np.random.default_rng(Q.SEED); m = 10000; W2 = np.zeros((m, len(order))); idx = {d: np.where(drv == d)[0] for d in D}
    for _ in range(len(D)):
        pick = g.integers(len(D), size=m)
        for j, d in enumerate(D):
            r = pick == j; k = idx[d]; W2[np.ix_(r, k)] += g.multinomial(len(k), np.full(len(k), 1/len(k)), size=r.sum())/len(k)/len(D)
    assert np.allclose(W2.sum(1), 1)
    print('\n(b) exact whole-drive redraw (126 compositions) | (c1) two-stage drives then blocks, 10,000 draws | (c2) leave-one-drive-out c_place values, jackknife t(4) interval')
    for n, (a, b) in V.items():
        X = Q.pair({'R': T}, a, b)['R']; v = P.two_lines(X); dx = Q.ends(Q.lines(X, Wx), p); d2 = Q.ends(Q.lines(X, W2)); L2 = Q.lines(X, W2)[:, 1]
        jk = np.array([P.two_lines(X[drv != d])[1] for d in D]); k = len(D); se = np.sqrt((k-1)/k*np.sum((jk-jk.mean())**2)); tq = 2.7764451
        print(f'{n}: c {f2(v[0])} drives [{f2(dx[0, 0])}, {f2(dx[1, 0])}] two-stage [{f2(d2[0, 0])}, {f2(d2[1, 0])}] | c_place {f2(v[1])} drives [{f2(dx[0, 1])}, {f2(dx[1, 1])}] '
              f'(includes 0: {dx[0, 1] <= 0 <= dx[1, 1]}) two-stage [{f2(d2[0, 1])}, {f2(d2[1, 1])}] (includes 0: {d2[0, 1] <= 0 <= d2[1, 1]}, share <= 0: {np.mean(L2 <= 0):.3f}) '
              f'| leave one drive out {", ".join(f2(x) for x in jk)}; jackknife t(4) [{f2(v[1]-tq*se)}, {f2(v[1]+tq*se)}] (includes 0: {v[1]-tq*se <= 0})')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
