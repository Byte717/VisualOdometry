"""L01_resample_units candidate 6: Table 6 row 2 "Both halves of ETH3D, ten scenes, reached it, a pass by the letter".
The registered Gate 2 bar is 15%, interval above 0 (experiments/R2/G2_RESULT.md, PROTOCOL.md "Scene bootstrap, 2,000 draws").
ETH3D-indoor has 5 scenes; its L3 gain 30.8 [0.6, 49.5] (N061) comes from experiments/R2/gates.py table(): 2,000 random draws, seed 0.
Here (a) the original gates.table on the per-image labels, (b) the same bootstrap listed exactly (all 126 multisets of 5 scenes,
paper_numbers_2.every / ends, as Table 4 does for sets with at most 10 places), (c) the original procedure with seeds 1..200.
Input: the per-image labels file of the session that ran Gate 2 (pack/devpack/records/eth3d/labels.jsonl; unlocked scenes only).
usage: py.sh L01_resample_units_6.py [labels.jsonl]"""
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
LAB = '/private/tmp/claude-501/s/926784174036/scratchpad/pack/devpack/records/eth3d/labels.jsonl'


def main(argc: int, *argv: str) -> int:
    sys.path[:0] = [f'{RA}/experiments/R2', f'{RA}/code']; import gates; import paper_numbers_2 as P2
    d, fail = gates.load([argv[1] if argc > 1 else LAB], 'gate2'); t = gates.table(d, 'L1')
    print('scenes:', {f: sorted(s) for f, s in d.items()}, 'failures', dict(fail))
    print('(a) ORIGINAL gates.table, seed 0, 2,000 draws (gain % [2.5, 97.5])')
    for a in ('L3', 'L4', 'L2'):
        for f in ('ETH3D-indoor', 'ETH3D-outdoor'): print(f'  {a} {f}: {t[a][f]["gain"][0]:.2f} [{t[a][f]["gain"][1]:.2f}, {t[a][f]["gain"][2]:.2f}]')
    print('  stored experiments/R2/gate2_eth3d.json: L3 indoor 30.84 [0.60, 49.47], outdoor 46.57 [25.82, 58.52]; L4 indoor 31.34 [0.67, 50.23]')
    print('(b) EXACT over all multisets of the 5 scenes, (c) original procedure with seeds 1..200')
    for a in ('L3', 'L4', 'L2'):
        for f in ('ETH3D-indoor', 'ETH3D-outdoor'):
            x = np.array([np.mean(s[a], 0)[0] for s in d[f].values()]); b = np.array([np.mean(s['L1'], 0)[0] for s in d[f].values()])
            W, p = P2.every(len(x)); g = 100*(1-(W@x)/(W@b)); lo, hi = P2.ends(g, p).ravel()
            lows = np.array([gates.table({f: d[f]}, 'L1', seed=s)[a][f]['gain'][1] for s in range(1, 201)])
            print(f'  {a} {f}: point {100*(1-x.mean()/b.mean()):.2f}; exact [{lo:.2f}, {hi:.2f}] over {len(p)} multisets; chance of a draw <= 0: {100*p[g <= 0].sum():.2f}%;'
                  f' seeds 1-200: lower end {lows.min():.2f} to {lows.max():.2f}, at or below 0 in {(lows <= 0).sum()} of 200')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
