"""C05_e28 candidate 2: is 80.3% (N431; PAPER_DRAFT.md section 1, 'without DIODE ... it is 80.3%'; ND2 part 5) fixed at its printed
precision? e28_without_diode_2.py line 85 pools Table F.1 of [1] over six sets as sum f_i*q_i / sum f_i, with q_i typed in to one decimal.
(a) original logic: line 85 with the typed-in f and q, and the stored .out.txt line.
(b) every set of integer size-only counts k_i (0 <= k_i <= f_i) whose share 100*k_i/f_i rounds to the typed q_i, alone and also
    constrained by [1]'s own pooled 79.3 over all seven sets; the exact six-set share for each.
usage: py.sh C05_e28_2.py"""
import itertools

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; SIX = [s for s in SEVEN if s != 'DIODE']


def main(argc: int, *argv: str) -> int:
    # (a) the expression of e28_without_diode_2.py line 85, verbatim inputs
    f = dict(zip(SEVEN, (259, 1086, 1477, 133, 2475, 5161, 5555))); q = dict(zip(SEVEN, (89.2, 94.8, 87.2, 92.5, 53.0, 77.2, 87.0)))
    p = lambda S: sum(f[s]*q[s] for s in S)/sum(f[s] for s in S)
    print(f'(a) original logic: seven sets {p(SEVEN):.4f} -> {p(SEVEN):.1f}; six sets {p(SIX):.4f} -> {p(SIX):.1f}')
    print('    stored:', [x for x in open(f'{RA}/code/x12/e28_without_diode_2.out.txt') if x.startswith('Table F.1')][0].strip().split(' | ', 1)[1])
    # (b) integer counts consistent with the one-decimal shares
    K = {s: [k for k in range(f[s]+1) if abs(100*k/f[s]-q[s]) <= .05+1e-12] for s in SEVEN}
    for s in SEVEN: print(f'    {s:8s} failures {f[s]:5d}, share {q[s]}: size-only counts possible {K[s]}')
    n6, n7 = sum(f[s] for s in SIX), sum(f.values())
    six = sorted({sum(c) for c in itertools.product(*[K[s] for s in SIX])}); print(f'(b) six-set exact share over all {len(six)} possible totals: ' + ', '.join(f'{100*v/n6:.3f}' for v in six))
    ok = [c for c in itertools.product(*[K[s] for s in SEVEN]) if 79.25 <= 100*sum(c)/n7 < 79.35]; v = sorted({sum(c[i] for i, s in enumerate(SEVEN) if s != 'DIODE') for c in ok})
    print(f'    with [1]\'s 79.3 over seven sets as a constraint ({len(ok)} of the combinations stay): six-set share {100*v[0]/n6:.3f} to {100*v[-1]/n6:.3f}; '
          f'rounded {sorted({round(100*x/n6, 1) for x in v})}; totals below 80.25: {sum(100*x/n6 < 80.25 for x in v)} of {len(v)}')
    print('    -> the printed 80.3 is 80.2 or 80.3 at its precision; which one needs the exact counts (or two-decimal shares) of Table F.1 of [1]')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
