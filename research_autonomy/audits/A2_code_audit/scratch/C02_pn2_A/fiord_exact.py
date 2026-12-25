"""Independent check of the FIORD exact intervals of A8 and A18: all 256 ordered draws of the 4 places, inverse-CDF quantiles,
and the atoms around the upper end (is 'behind' robust to the quantile rule?)."""
import itertools
import json
import sys
import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code')
import paper_numbers as P
import c1_score as c1

PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'


def show(name, A, a, b):
    """A: places x columns of mean |e| per place; gain of a over b for every ordered draw of the places."""
    n = len(A); g = []
    for idx in itertools.product(range(n), repeat=n):
        D = A[list(idx)].mean(0); g.append(100*(1-D[a]/D[b]))
    g = np.sort(np.array(g)); pt = 100*(1-A.mean(0)[a]/A.mean(0)[b])
    lo, hi = g[int(np.ceil(.025*len(g)))-1], g[int(np.ceil(.975*len(g)))-1]
    vals, cnt = np.unique(np.round(g, 6), return_counts=True)
    print(f'{name}: {pt:.2f} [{lo:.2f}, {hi:.2f}] from {len(g)} ordered draws; top atoms (value, count of 256):', [(round(v, 2), c) for v, c in zip(vals[-6:], cnt[-6:])])


def main(argc, *argv):
    np.seterr(all='ignore')
    T = P.table(PUB, 'K', [P.UK, P.UD, P.M2], False)['FIORD']; A = np.array([np.abs(p).mean(0) for p in T])
    print('A8 FIORD places', len(T), [len(p) for p in T])
    show('A8 UniK3D-L over MoGe-2, K', A, 0, 2); show('A8 UniDepthV2-L over MoGe-2, K', A, 1, 2)
    v = json.load(open(f'{RA}/results/r4_C1/verdict.json')); R = c1.rows([f'{RA}/results/r4_C1/runs/b{i}/panel/FIORD.jsonl' for i in range(3)], lambda r: True)['FIORD']
    d = {}; [d.setdefault(r['site'], []).append([r['old'], r['old']+v['shift'], *r['new']]) for r in R]
    A = np.array([np.abs(np.array(x)).mean(0) for x in d.values()]); A = np.c_[A[:, :2], A[:, 2:].mean(1)]
    print('A18 FIORD sites', len(d), [len(x) for x in d.values()], 'shift', v['shift'])
    show('A18 network over MoGe-2', A, 2, 0); show('A18 network over MoGe-2 + const', A, 2, 1); show('A18 const alone over MoGe-2', A, 1, 0)
    A2 = np.array([np.abs(np.array(x)[:, [0, 0]] + [0, .0407]).mean(0) for x in d.values()]); A2 = np.c_[A2, [np.abs(np.array(x)[:, 2:]).mean(0).mean() for x in d.values()]]
    show('A18 network over MoGe-2 + .0407 (rounded)', A2, 2, 1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
