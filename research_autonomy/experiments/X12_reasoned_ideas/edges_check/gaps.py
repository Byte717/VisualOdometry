"""How often does the stored truth have valid depth on BOTH sides right at a depth jump? (192 px wide maps, nearest sampling)"""
import collections, glob, math, sys
from locked import keep
from npz import load
D = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/'
for dom in sys.argv[1:]:
    c = collections.Counter(); scored = near_edge = 0
    for path in filter(keep, sorted(glob.glob(D + 'maps/%s_*.npz' % dom))):
        (h, w), _, g = load(path, {'gt'})['gt']
        for y in range(h):
            row = g[y * w:(y + 1) * w]; last = None
            for x, v in enumerate(row):
                if v > 0:
                    if last is not None and x - last <= 6 and abs(math.log(v / row[last])) >= .15:
                        c[x - last] += 1
                    last = x
    n = sum(c.values())
    print(dom, 'jumps with ln ratio >= .15 along rows:', n, {k: round(c[k] / n, 3) for k in sorted(c)} if n else '')
