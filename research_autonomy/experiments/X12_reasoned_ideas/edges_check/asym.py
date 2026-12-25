"""Exposed photos, description only. At true depth edges: which side does the model's edge eat?
t = 0 where the prediction equals the near side's inner value, 1 where it equals the far side's inner value (in ln depth).
S = t(last near pixel) + t(first far pixel) - 1.  S < 0: the near thing is drawn too fat.  S = 0: no lean."""
import collections
import glob
import math
import random
import sys
from locked import keep
from npz import load

D = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/'
MODEL, IN, GAP = 'A.vitl', 3, 3
dom = sys.argv[1]
rows = []
info = collections.Counter()
for path in filter(keep, sorted(glob.glob(D + 'maps/%s_*.npz' % dom))):
    a = load(path, {'gt', MODEL})
    (h, w), _, g = a['gt']
    p = a[MODEL][2]
    G = [math.log(v) if v > 0 and v < 1e9 else None for v in g]
    P = [math.log(v) if v > 0 and v < 1e9 else None for v in p]
    info['photos'] += 1
    info['valid'] += sum(v is not None for v in G)
    info['all'] += h * w
    out = []
    for step, n_lines, n_len, base in ((1, h, w, w), (w, w, h, 1)):
        for line in range(n_lines):
            s0 = line * base
            for i in range(IN, n_len - IN - 1):
                A = G[s0 + i * step]
                if A is None:
                    continue
                for gap in range(1, GAP + 2):
                    j = i + gap
                    if j + IN >= n_len:
                        break
                    B = G[s0 + j * step]
                    if B is not None:
                        break
                else:
                    continue
                if B is None or j + IN >= n_len:
                    continue
                r = abs(A - B)
                if r < 0.15:
                    continue
                near, far, sgn = (i, j, 1) if A < B else (j, i, -1)
                gn, gf = min(A, B), max(A, B)
                ok = True
                for k in range(1, IN + 1):
                    u, v = G[s0 + (near - sgn * k) * step], G[s0 + (far + sgn * k) * step]
                    if u is None or v is None or abs(u - gn) > .05 or abs(v - gf) > .05:
                        ok = False
                        break
                if not ok:
                    info['edge_not_clean'] += 1
                    continue
                pn, pf = P[s0 + (near - sgn * IN) * step], P[s0 + (far + sgn * IN) * step]
                a0, b0 = P[s0 + near * step], P[s0 + far * step]
                a1, b1 = P[s0 + (near - sgn) * step], P[s0 + (far + sgn) * step]
                if None in (pn, pf, a0, b0, a1, b1):
                    continue
                q = pf - pn
                info['clean'] += 1
                if q < .5 * r:
                    info['jump_missed'] += 1
                    out.append((r, q, None, None, None, None, gap, step, sgn))
                    continue
                f = lambda x: min(1.5, max(-.5, (x - pn) / q))
                out.append((r, q, f(a0), f(b0), f(a1), f(b1), gap, step, sgn))
    rows.append((path.split('/')[-1], out))
print(dom, dict(info), 'valid share %.3f' % (info['valid'] / info['all']))
random.seed(1)
mean = lambda x: sum(x) / len(x)


def table(sel):
    """photo-weighted means with a photo bootstrap"""
    per = []
    for _, out in rows:
        o = [e for e in out if sel(e) and e[2] is not None]
        if len(o) >= 5:
            per.append((mean([e[2] + e[3] - 1 for e in o]), mean([e[4] + e[5] - 1 for e in o]), mean([e[2] for e in o]), mean([e[3] for e in o]), len(o)))
    if len(per) < 3:
        return 'photos %d' % len(per)
    bs = sorted(mean([x[0] for x in random.choices(per, k=len(per))]) for _ in range(2000))
    return 'photos %d edges %d  t_near %.3f t_far %.3f  S0 %.3f [%.3f, %.3f]  S1 %.3f' % (
        len(per), sum(x[4] for x in per), mean([x[2] for x in per]), mean([x[3] for x in per]), mean([x[0] for x in per]), bs[50], bs[1949], mean([x[1] for x in per]))


for lo, hi in ((.15, 9), (.15, .3), (.3, .6), (.6, 1.0), (1.0, 9)):
    print('  ln jump %.2f-%.2f' % (lo, hi), table(lambda e: lo <= e[0] < hi))
for g in range(1, GAP + 2):
    print('  gap', g, table(lambda e: e[6] == g))
print('  near side left/top ', table(lambda e: e[8] == 1), '\n  near side right/bot', table(lambda e: e[8] == -1))
allr = [e for _, o in rows for e in o]
if allr:
    print('  jump ratio pred/true, median', round(sorted(e[1] / e[0] for e in allr)[len(allr) // 2], 3), 'missed share', round(sum(e[2] is None for e in allr) / len(allr), 3))
