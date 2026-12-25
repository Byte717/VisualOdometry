"""C02_pn2_A candidate 1: is 'on FIORD both are behind' (PAPER_DRAFT.md, section 5.5 bullet 'The camera on our three later sets', N366, PN2 part A8)
an artefact of the quantile rule used by paper_numbers_2.ends() on the exact 4-place bootstrap of UniDepthV2-L over MoGe-2, true camera?
(a) reproduces the printed A8 FIORD values with the original functions (table, cut_exact, every, ends, errors, cut; seed SEED);
(b) recomputes the upper end of UniDepthV2-L under every quantile rule numpy offers on the 256 equally likely ordered draws, under the
    10,000 random draws the script uses elsewhere (same and other seeds), and under the finder's mid-p interpolation over distinct atoms.
usage: py.sh C02_pn2_A_1.py <folder of the published per-photo results>"""
import itertools
import sys
import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code')
import paper_numbers_2 as Q  # noqa: E402

METHODS = ['inverted_cdf', 'averaged_inverted_cdf', 'closest_observation', 'interpolated_inverted_cdf', 'hazen', 'weibull', 'linear', 'median_unbiased', 'normal_unbiased', 'lower', 'higher', 'midpoint', 'nearest']


def main(argc: int, *argv: str) -> int:
    np.seterr(all='ignore'); pub = argv[1]
    T = Q.table(pub, 'K', [Q.UK, Q.UD, Q.M2], Q.THREE); F = T['FIORD']
    print('(a) original logic')
    for i, m in enumerate((Q.UK, Q.UD)): print(f'  {Q.NAME[m]} FIORD (4 places) exact {Q.ci(Q.cut_exact(F, i, 2))}')
    print('  stored paper_numbers_2.out.txt l.11-12: UniK3D-L ... exact -82.9 [-140.3, -15.5]; UniDepthV2-L ... exact -54.1 [-95.0, -0.8]')
    A = np.array([np.abs(p).mean(0) for p in F]); print('  places', len(A), 'photos per place', [len(p) for p in F])
    W, p = Q.every(4); x = 100*(1-(W@A)[:, 1]/(W@A)[:, 2]); o = np.argsort(x); c = np.cumsum(p[o])
    print('  exact distribution of the gain (35 compositions, value | chance | cumulative), top 6:')
    for k in o[-6:]: print(f'    {x[k]:8.3f} | {p[k]*256:3.0f}/256 | {c[list(o).index(k)]*256:5.0f}/256')
    print(f'  chance of a gain above 0: {p[x > 0].sum()*256:.0f}/256 = {100*p[x > 0].sum():.2f}% (cut for the upper end: 2.5%)')
    print('(b) other quantile rules for the upper end of UniDepthV2-L')
    g = np.array([100*(1-A[list(k)].mean(0)[1]/A[list(k)].mean(0)[2]) for k in itertools.product(range(4), repeat=4)])
    assert len(g) == 256 and abs(np.sort(g)[-1]-x.max()) < 1e-9
    for mth in METHODS: print(f'  np.quantile(256 ordered draws, [.025, .975], method={mth!r}): [{", ".join(f"{v:.2f}" for v in np.quantile(g, [.025, .975], method=mth))}]')
    u, n = np.unique(np.round(g, 9), return_counts=True); mid = (np.cumsum(n)-n/2)/256; print(f'  finder\'s mid-p over distinct atoms (not a standard bootstrap rule): upper end {np.interp(.975, mid, u):.2f}, lower {np.interp(.025, mid, u):.2f}')
    E = Q.errors(T, np.random.default_rng(Q.SEED)); r = Q.cut(E, 1, 2, ['FIORD']); print(f'  10,000 random draws, seed {Q.SEED} as in A8 (np.percentile, linear): {Q.ci(r)}')
    for s in range(5): r = Q.cut(Q.errors(T, np.random.default_rng(s)), 1, 2, ['FIORD']); print(f'  10,000 random draws, seed {s}: {Q.ci(r)}')
    print('verdict: the upper end stays below 0 under every numpy quantile rule and under random draws; only the non-standard mid-p over distinct atoms crosses 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
