"""T02 #3 (audit A2): foot fault hits drawn independently per ruler group, though the fault is a shift fixed to the scanner.

chance.py:13 d*(g.random(31) < share(p_all)). PAPER_DRAFT Table 2 (l.193) "by a shift fixed to the scanner"; foot.md:1
"one lens shift per scanner"; JUDGE.md 6.2 "all three of the only scanner on which the fault was seen". The 31 ruler groups lie in
7 lens sets of 3,7,3,4,3,9,2 (m1.py, output.txt:68). Variant: hits per lens set, np.repeat(g.random(7) < share, LENS).
Changes the RNG stream, so the comparison is many-draw: seeds 1-8 x 1200 worlds per set, rows mid, mended, unknown
(row 'all' is the same in both models). Variant C (sensitivity): also one k == 0 size per lens set.
"""
import time, numpy as np
from T02_repair_trial_odds_common import run, ROWS, SHORT, sizes, filed_line, filed_block, both


def main(argc: int, *argv: str) -> int:
    S, sha = sizes(); t0 = time.time(); print('sizes.npy sha256[:16]', sha)
    rows = [r for r in ROWS if SHORT[r[0]] in ('mid', 'mended', 'unknown')]; P = {v: {r[0]: [] for r in rows} for v in ('filed', 'lens', 'lens+size')}
    for seed in range(1, 9):
        for v, kw in (('filed', {}), ('lens', dict(lens=True)), ('lens+size', dict(lens=True, lens_size=True))):
            R = run(seed, 1200, rows if v != 'lens+size' else rows[:1], S=S, **kw)
            for label in R:
                P[v][label].append((R[label]['F'], R[label]['T']))
                if seed in (1, 2) and v == 'filed' and SHORT[label] in ('mid', 'mended'):
                    print(f'  seed {seed} {SHORT[label]:7s} as filed, line identical to output.txt: {filed_line(label, R[label]["F"], R[label]["T"]) == filed_block(seed)[[r[0] for r in ROWS].index(label)]}; words and makers {both(R[label]["F"])*both(R[label]["T"]):.3f}')
    for v in P:
        for label, L in P[v].items():
            if not L: continue
            F = np.concatenate([x[0] for x in L]); T = np.concatenate([x[1] for x in L]); ps = [both(f)*both(t) for f, t in L]
            print(f'  {v:9s} {SHORT[label]:8s} bF {both(F):.4f} bT {both(T):.4f} | words and makers, pooled {both(F)*both(T):.4f}; seeds 1+2 mean {np.mean(ps[:2]):.4f}; per seed {min(ps):.4f}..{max(ps):.4f}')
    print(f'{time.time()-t0:.0f} s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
