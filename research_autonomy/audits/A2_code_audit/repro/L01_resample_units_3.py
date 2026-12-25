"""L01_resample_units candidate 3: round-3 idea tests (Table 6 row 1) split and redraw NYUv2 and DDAD photo by photo.
experiments/R3_explore/lib.py: published() and half_map() use r10_dimed.group, which returns the file name for NYUv2 and DDAD,
so each photo is its own "scene" both for the dev/judge split and for the scene bootstrap of lib.compare().
The one judged idea whose verdict rests on an interval end near 0 and that uses NYUv2 and DDAD is driver-5 (killed by the checker on
"partial vs full -1.4 [-2.5, -0.4]", RESULTS.md and focal-gain/CHECK.md). Here driver-5 is rebuilt with the original code path
(focal-gain/test.py driver5(), lib.split, lib.compare, seed 0, 2,000 draws) and then
  (b1) scored with NYUv2 and DDAD grouped in the blocks of section 3.1 (8 photo numbers, 80 frame numbers), halves kept;
  (b2) with halves also split by these blocks (what "split by scene" of section 5.6 would mean), fit and score redone.
Read only: lib.judge() is NOT called (it appends to judge_log.jsonl). The pack index of the old session is read for scene names only.
usage: py.sh L01_resample_units_3.py [unpacked DIMED folder that holds results/main]"""
import collections
import re
import sys
from pathlib import Path

import numpy as np

RA = Path('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy')


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, str(RA/'experiments/R3_explore')); import lib
    lib.DIMED = Path(argv[1] if argc > 1 else '/private/tmp/claude-501/s/696709316433/scratchpad/dimed')
    ENS = lib.ENS
    U = [lib.published(m) for m in ENS]; K = [lib.published(m+'_withK') for m in ENS]
    every = set().union(*U); keys = sorted(k for k in every if all(k in u for u in U))
    eU = {k: float(np.mean([u[k] for u in U])) for k in keys}
    c = {k: (float(np.mean([v[k] for v in K]))-eU[k] if all(k in v for v in K) else 0.0) for k in keys}

    def score(E):
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for k, v in E.items(): by[k[0]][k[1]].append(abs(v))
        return float(np.mean([np.mean([np.mean(v) for v in S.values()]) for S in by.values()]))

    grid = np.linspace(-0.5, 2.0, 501)

    def run(eU, c, H):
        dev = {k: v for k, v in eU.items() if H[k[:2]] == 'dev'}; ev = {k: v for k, v in eU.items() if H[k[:2]] == 'judge'}
        fams = sorted({k[0] for k in eU}); a = {}
        for F in fams:
            train = [k for k in dev if k[0] != F]; a[F] = float(grid[np.argmin([score({k: eU[k]+x*c[k] for k in train}) for x in grid])])
        part = {k: eU[k]+a[k[0]]*c[k] for k in ev}; full = {k: eU[k]+c[k] for k in ev}; return a, ev, part, full

    block = lambda k: (k[0], str(int(re.findall(r'\d+', k[2])[-1])//8) if k[0] == 'NYUv2' else str(int(k[2].split('/')[1])//80) if k[0] == 'DDAD' else k[1], k[2])
    show = lambda r: f"{r['macro']['gain_pct']:.2f} [{r['macro']['ci'][0]:.2f}, {r['macro']['ci'][1]:.2f}] ({r['macro']['scenes']} units; NYUv2 {r['families']['NYUv2']['scenes']}, DDAD {r['families']['DDAD']['scenes']})"

    H = lib.half_map(); a, ev, part, full = run(eU, c, H)
    print('(a) ORIGINAL LOGIC (photo = scene for NYUv2 and DDAD), judge half')
    print('  fractions fitted leaving one set out:', {F: round(x, 3) for F, x in a.items()}, '| RESULT.md: DDAD 0.73, DIODE 0.90, ETH3D 0.73, HAMMER 0.96, KITTI 0.80, NYUv2 0.82, iBims-1 0.81')
    o = {n: lib.compare(b, x) for n, (b, x) in {'partial vs frozen': (ev, part), 'full vs frozen': (ev, full), 'partial vs full': (full, part)}.items()}
    for n, r in o.items(): print(f'  {n}: {show(r)}')
    print('  judge_log / RESULT.md: partial vs frozen 11.83 [7.56, 16.66]; full vs frozen 13.03 [8.16, 18.37]; partial vs full -1.38 [-2.48, -0.42]')

    print('\n(b1) SAME HALVES, NYUv2 and DDAD scored in blocks (8 photo numbers, 80 frame numbers), seed 0 and 2,000 draws as lib.compare')
    rb = lambda E: {block(k): v for k, v in E.items()}
    for n, (b, x) in {'partial vs frozen': (ev, part), 'full vs frozen': (ev, full), 'partial vs full': (full, part)}.items():
        r = lib.compare(rb(b), rb(x)); hi = [lib.compare(rb(b), rb(x), seed=s)['macro']['ci'][1] for s in range(1, 21)] if n == 'partial vs full' else []
        print(f'  {n}: {show(r)}'+(f'; upper end over seeds 1-20: {min(hi):.2f} to {max(hi):.2f}, above 0 in {sum(h > 0 for h in hi)} of 20' if hi else ''))
    hp = [lib.compare(full, part, seed=s)['macro']['ci'][1] for s in range(1, 21)]
    print(f'  (photo units, for comparison) partial vs full upper end over seeds 1-20: {min(hp):.2f} to {max(hp):.2f}')

    print('\n(b2) HALVES SPLIT BY THESE BLOCKS (lib.halves on block names), fit on dev and scored on judge, blocks as units')
    eB = rb(eU); cB = rb(c); HB = dict(H)
    for F in ('NYUv2', 'DDAD'):
        HB.update({(F, s): v for s, v in lib.halves({k[1] for k in eB if k[0] == F}).items()})
    a2, ev2, part2, full2 = run(eB, cB, HB)
    print('  fractions:', {F: round(x, 3) for F, x in a2.items()})
    for n, (b, x) in {'partial vs frozen': (ev2, part2), 'full vs frozen': (ev2, full2), 'partial vs full': (full2, part2)}.items(): print(f'  {n}: {show(lib.compare(b, x))}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
