"""T02 #1 (audit A2): trucks makers' truth scored as if part (b) found the whole height fault.

chance.py:18 own = t(r[0], r[1]+d, *r[2:]) for both sets. gate.md:53 ("On trucks today's (b) misses the height; that truth
would pass by blindness"), JUDGE.md:34 ("Part (b) and the readers miss it") and after_misfit/review_numbers.md:46 / N452
((b) finds -3, -3, -32, +16, -2, +6 mm where -44 was due) say the plan's (b) does not see the truck height; the owner did
not allow mending (b) (JUDGE.md section 6.4). Fixed: trucks makers' arm own = t(*r) (rest only). Foot unchanged.
Part A: seeds 1 and 2, N 1200, all rows: filed lines reproduced byte for byte, then the fixed product on the SAME worlds.
Part B: many-draw pool, seeds 1-8 x 1200 worlds (seeds 3-8 run rows mid, mended, all, unknown only), paired.
"""
import time, numpy as np
from T02_repair_trial_odds_common import run, ROWS, SHORT, sizes, filed_line, filed_block, both


def main(argc: int, *argv: str) -> int:
    S, sha = sizes(); t0 = time.time(); print('sizes.npy sha256[:16]', sha)
    pool = {}
    print('A. Judge seeds (JUDGE.md "two seeds"; middle .015 = mean of .016 and .014)')
    for seed in (1, 2):
        R = run(seed, 1200, ROWS, blindT=True, S=S); filed = filed_block(seed)
        for i, (label, *_) in enumerate(ROWS):
            F, T, TB = R[label]['F'], R[label]['T'], R[label]['TB']; line = filed_line(label, F, T)
            pool.setdefault(label, []).append((F, T, TB))
            bT, bTB = both(T), (T[:, 0] & TB).mean()
            print(f'  seed {seed} {SHORT[label]:8s} filed line identical: {line == filed[i]} | words and makers as filed {both(F)*bT:.3f} (bT {bT:.3f}) -> trucks (b) blind {both(F)*bTB:.3f} (bT {bTB:.3f})')
    for label, *_ in ROWS:
        a = np.mean([both(F)*both(T) for F, T, TB in pool[label]]); b = np.mean([both(F)*(T[:, 0] & TB).mean() for F, T, TB in pool[label]])
        print(f'  two-seed mean, {SHORT[label]:8s}: as filed {a:.4f} -> trucks (b) blind {b:.4f}')
    rows = [r for r in ROWS if SHORT[r[0]] in ('mid', 'mended', 'all', 'unknown')]
    for seed in range(3, 9):
        R = run(seed, 1200, rows, blindT=True, S=S)
        for label, *_ in rows: pool[label].append((R[label]['F'], R[label]['T'], R[label]['TB']))
    print('B. Pooled seeds 1-8, 9,600 worlds per set (product of pooled pass rates; per-seed products min..max)')
    for label, *_ in rows:
        F = np.concatenate([x[0] for x in pool[label]]); T = np.concatenate([x[1] for x in pool[label]]); TB = np.concatenate([x[2] for x in pool[label]])
        ps = [both(f)*both(t) for f, t, _ in pool[label]]; pb = [both(f)*(t[:, 0] & tb).mean() for f, t, tb in pool[label]]
        print(f'  {SHORT[label]:8s} bF {both(F):.4f} | bT as filed {both(T):.4f} -> blind {(T[:, 0] & TB).mean():.4f} | product as filed {both(F)*both(T):.4f} ({min(ps):.4f}..{max(ps):.4f}) -> blind {both(F)*(T[:, 0] & TB).mean():.4f} ({min(pb):.4f}..{max(pb):.4f})')
    print(f'{time.time()-t0:.0f} s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
