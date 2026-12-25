"""After the recount: gate 5's third test with the size as the rules say (median), from the saved pixels.

python after_gate5.py      on ilab3. count.py used the mean size within a half (motion.py, shift); the rules say median.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/common/users/' + os.environ['USER'] + '/x20/v5')
import motion as M


def main(argc: int, *argv: str) -> int:
    D = os.path.expandvars('/freespace/local/$USER/x20/ddad')
    rows = [json.loads(x) for x in open(D + '/rows_all.jsonl')] if os.path.exists(D + '/rows_all.jsonl') else None
    P = np.load(D + '/pixels.npy')
    k, h, b, l, lu, m, mu, ro = P.T[:8]
    c, g = l - lu, m - mu
    seen = np.isfinite(c) & np.isfinite(g) & (abs(c) <= .2) & (c != 0)
    half, per_photo, once, rough, rough_used = [], [], [], [], []
    for p in np.unique(k):
        used = []
        for s in (0, 1):
            i = seen & (k == p) & (h == s)
            f = [i & (b == q) for q in range(5)]
            f = [j for j in f if j.sum() >= 5]
            if len(f) < 3 or sum(j.sum() for j in f) < 50:
                continue
            w = np.concatenate([abs(c[j]) / j.sum() for j in f])
            a = np.concatenate([np.where(j)[0] for j in f])
            half.append((p, M.weighted_median(g[a] / c[a], w), w.sum() / len(f), np.median(abs(c[a]))))
            used.append(a)
        i = (k == p) & np.isfinite(ro)
        if np.isfinite(m[k == p]).any() and i.any():
            rough.append((p, np.median(ro[i & (h == h[i][0])])))
        if used:
            a = np.concatenate(used)
            per_photo.append((p, np.median(abs(c[a]))))
            n = int((k == p).sum() / len(np.unique(h[k == p])))
            first = np.where(k == p)[0][0]
            once.append((p, np.median(abs(c[first + np.unique((a - first) % n)]))))
            rough_used.append((p, np.nanmedian(ro[a])))
    half, per_photo, once, rough, rough_used = map(np.array, (half, per_photo, once, rough, rough_used))
    r = np.median(rough[:, 1])
    print('halves', len(half), 'photos', len(per_photo), 'roughness', r.round(5), 'over the slope pixels only', np.median(rough_used[:, 1]).round(5))
    sizes = {'mean in a half (as count.py did)': half[:, [0, 2]], 'median in a half': half[:, [0, 3]], 'median in a photo, both halves': per_photo, 'median in a photo, each pixel once': once}
    rng = np.random.default_rng(0)
    ph = np.unique(half[:, 0])
    draws = [rng.choice(ph, len(ph)) for _ in range(2000)]
    look = lambda t: {p: t[t[:, 0] == p, 1] for p in ph}
    R = look(rough)
    for name, t in sizes.items():
        T, s = look(t), np.median(t[:, 1])
        q = [np.median(np.concatenate([R[p] for p in d])) / np.median(np.concatenate([T[p] for p in d])) for d in draws]
        print(f'{name}: size {s:.5f}, roughness / size {r / s:.3f} (photos redrawn, 5 to 95%: {np.percentile(q, 5):.3f} to {np.percentile(q, 95):.3f}; above .4 in {np.mean(np.array(q) > .4):.0%})', 'too rough' if r > .4 * s else 'method does not work')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
