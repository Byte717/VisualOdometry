"""X20, last pilot: which steady-slope rule? Practice on the first pilot's saved pixels (8 scenes already seen).
Prints slope of gate 5 and coverage only, not the scene values.   python practice.py   on ilab3
"""
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/common/users/' + os.environ['USER'] + '/x20/v5')
import motion as M
from count import lines


def main(argc: int, *argv: str) -> int:
    D = os.path.expandvars('/freespace/local/$USER/x20/ddad')
    scene = [r['scene'] for r in lines(sorted(glob.glob(D + '/out/rows_*.jsonl')))]
    k, h, b, l, lu, m, mu, ro, lo, hi = np.load(D + '/pixels.npy').T[:10]
    c, g, up, dn = l - lu, m - mu, lo - l, l - hi
    low, big = np.minimum(abs(up), abs(dn)), np.maximum(abs(up), abs(dn))
    fine = np.isfinite(up) & np.isfinite(dn) & (big <= .2)
    seen = np.isfinite(g)
    rules = {'all with both changes': fine & (c != 0)}
    for q in (.5, .7):
        for t in (0, .003, .005, .01):
            rules[f'steady {q}, at least {t}'] = fine & (up * dn > 0) & (low >= q * big) & (low >= t)
    for name, ok in rules.items():
        for need in (5, 20):
            s, n = collections.defaultdict(list), 0
            for p in np.unique(k):
                for z in (0, 1):
                    i = ok & seen & (k == p) & (h == z)
                    f = [i & (b == q) for q in range(5)]
                    f = [j for j in f if j.sum() >= need]
                    if len(f) < 2 or sum(j.sum() for j in f) < 30:
                        continue
                    w = np.concatenate([abs(c[j]) / j.sum() for j in f])
                    s[scene[int(p)]].append(M.weighted_median(np.concatenate([g[j] / c[j] for j in f]), w))
                    n += 1
            e = [np.median(v) for v in s.values()]
            pooled = [round(M.weighted_median(g[i] / c[i], abs(c[i])), 2) if (i := ok & seen & (b == q)).sum() > 30 else None for q in range(5)]
            print(f'{name}, {need} per fifth: slope {np.median(e) if e else np.nan:.2f}, scenes {len(e)} from {min(e, default=np.nan):.2f} to {max(e, default=np.nan):.2f}, halves {n} | steady share of drawn pixels {ok.mean():.2f}, by fifth {[round(float(ok[b == q].mean()), 2) for q in range(5)]}, of scoring ones {(ok & seen).sum() / seen.sum():.2f} | slope by fifth {pooled}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
