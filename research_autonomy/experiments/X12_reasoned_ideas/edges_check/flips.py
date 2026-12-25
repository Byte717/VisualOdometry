"""Exposed photos, description only. Native pixels, no resampling between truth and prediction.
Near a true depth jump: how often does a FAR pixel get the NEAR depth (fat rim), and how often a NEAR pixel the FAR depth (thin rim)?"""
import collections
import glob
import json
import math
import random
import sys
from locked import keep
from npz import load

D = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/'
dom, model, rad = sys.argv[1], sys.argv[2], float(sys.argv[3])
hw = {}
for l in open(D + 'records.jsonl'):
    r = json.loads(l)
    if 'hw' in r:
        hw[r['domain'], r['index']] = r['hw'], r['scene']
BINS = (.15, .3, .6, 1.0, 9)
per = []
for path in filter(keep, sorted(glob.glob(D + 'samples/%s_*.npz' % dom))):
    idx = int(path[-7:-4])
    (h, w), scene = hw[dom, idx]
    a = load(path, {'gt', 'pick', model})
    g, pk, p = a['gt'][2], a['pick'][2], a[model][2]
    unit = w / 512.                       # native pixels per working pixel (short side 384)
    R = rad * unit
    pts = [(k % w, k // w, math.log(gg), math.log(pp)) for k, gg, pp in zip(pk, g, p) if gg > 0 and pp > 0 and pp < 1e9]
    cell = collections.defaultdict(list)
    for i, q in enumerate(pts):
        cell[int(q[0] // R), int(q[1] // R)].append(i)
    cnt = collections.Counter()
    for (cx, cy), mem in cell.items():
        near_ids = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in cell.get((cx + dx, cy + dy), ())]
        zs = [pts[j][2] for j in near_ids]
        if max(zs) - min(zs) < .15:
            continue
        for i in mem:
            x, y, gi, pi = pts[i]
            same, other = [], []
            bad = False
            for j in near_ids:
                q = pts[j]
                if j == i or (q[0] - x) ** 2 + (q[1] - y) ** 2 > R * R:
                    continue
                d = q[2] - gi
                if abs(d) < .05:
                    same.append(q[3])
                elif abs(d) > .15:
                    other.append((d, q[3]))
                else:
                    bad = True
                    break
            if bad or len(same) < 2 or len(other) < 2:
                continue
            ds = [d for d, _ in other]
            if max(ds) - min(ds) > .15 or max(ds) * min(ds) < 0:
                continue
            r = sorted(ds)[len(ds) // 2]
            ps, po = sorted(same)[len(same) // 2], sorted(v for _, v in other)[len(other) // 2]
            q = po - ps
            if q * r <= 0 or abs(q) < .5 * abs(r):
                continue
            b = sum(abs(r) >= e for e in BINS) - 1
            side = 'near' if r > 0 else 'far'      # the other surface is farther: this pixel is near
            cnt[side, b, 'n'] += 1
            cnt[side, b, 'flip'] += (pi - ps) / q > .5
    per.append((scene, cnt))
random.seed(1)


def rates(sample, bs):
    n = lambda s, k: sum(c[s, b, k] for _, c in sample for b in bs)
    fa, na = n('far', 'n'), n('near', 'n')
    if not fa or not na:
        return None
    return n('far', 'flip') / fa, n('near', 'flip') / na, fa, na


print(dom, model, 'radius %.0f working px' % rad, 'photos', len(per), 'scenes', len({s for s, _ in per}))
for name, bs in (('all', range(4)), ('.15-.3', [0]), ('.3-.6', [1]), ('.6-1.0', [2]), ('>1.0', [3])):
    r = rates(per, bs)
    if r is None:
        print('  ', name, 'too few')
        continue
    d = []
    for _ in range(500):
        q = rates(random.choices(per, k=len(per)), bs)
        if q:
            d.append(q[0] - q[1])
    d.sort()
    print('   jump %-7s far drawn near %.3f (n %d)   near drawn far %.3f (n %d)   difference %+.3f [%+.3f, %+.3f]' % (
        name, r[0], r[2], r[1], r[3], r[0] - r[1], d[int(.025 * len(d))], d[int(.975 * len(d)) - 1]))
