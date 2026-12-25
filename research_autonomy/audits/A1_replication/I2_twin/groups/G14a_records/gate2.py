"""Recompute the many-view rows of Table 6 from per-frame Gate 2 records.

Records: iLab iLab:vo/results/g2/{eth3d,arkv,av2}/labels.jsonl (copied to raw/,
md5 checked). One row per frame and arm, e_med = median over pixels of ln(pred/true).
Arms (R2/PROTOCOL.md Amendment 1, read for method only):
  L1 = frozen four-model ensemble per image, no camera
  L2 = L1 times exp(median_j r_j - r_i): all frames of a scene share one consensus size
  L3 = as L2, members run with the scene's single SfM focal ("labels from many views")
Paper section 3.1: |e| averaged with photos equal within a place (scene), places equal within
a set, sets equal; gain % = 100 (1 - M_new / M_ref); intervals by redrawing whole places with
replacement within each set, same draw for both arms, percentile method.
"""
import json
import os
import collections
import itertools
import math
import numpy as np


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    d = collections.defaultdict(dict)
    for r in rows:
        d[r['id']][r['arm']] = r
    return d


def scene_means(d, arm, fam_filter=None, covered_only=False):
    """Return {family: {scene: mean |e| over frames}} for one arm."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for fid, v in d.items():
        r = v[arm]
        if fam_filter and r['family'] not in fam_filter:
            continue
        if covered_only and not v['L2']['covered']:
            continue
        acc[r['family']][r['scene']].append(abs(r['e_med']))
    return {f: {s: float(np.mean(x)) for s, x in sd.items()} for f, sd in acc.items()}


def as_arrays(ref, new, strata):
    """strata: list of lists of families; each stratum is one 'set' of places."""
    out = []
    for fams in strata:
        scenes = [(f, s) for f in fams for s in sorted(ref[f])]
        a = np.array([ref[f][s] for f, s in scenes])
        b = np.array([new[f][s] for f, s in scenes])
        out.append((a, b))
    return out


def gain_point(arrs):
    mref = np.mean([a.mean() for a, b in arrs])
    mnew = np.mean([b.mean() for a, b in arrs])
    return 100.0 * (1.0 - mnew / mref), mref, mnew


def boot(arrs, seed, B=1000):
    rng = np.random.default_rng(seed)
    mref = np.zeros(B)
    mnew = np.zeros(B)
    for a, b in arrs:
        n = len(a)
        idx = rng.integers(0, n, size=(B, n))
        mref += a[idx].mean(axis=1)
        mnew += b[idx].mean(axis=1)
    mref /= len(arrs)
    mnew /= len(arrs)
    g = 100.0 * (1.0 - mnew / mref)
    return np.percentile(g, 2.5), np.percentile(g, 97.5)


def multisets(n):
    """All count vectors k (len n, sum n) with their multinomial count n!/prod k_i!."""
    res = []
    for combo in itertools.combinations_with_replacement(range(n), n):
        k = np.bincount(combo, minlength=n)
        c = math.factorial(n)
        for x in k:
            c //= math.factorial(int(x))
        res.append((k, c))
    return res


def exact(arrs):
    """Exact distribution over all ordered draws (stratified); percentile ends, 5 methods."""
    per = []
    for a, b in arrs:
        n = len(a)
        ms = multisets(n)
        K = np.array([k for k, c in ms], dtype=float)
        C = np.array([c for k, c in ms], dtype=object)
        per.append((K @ a / n, K @ b / n, C))
    # combine strata (cartesian product)
    if len(per) == 1:
        ra, rb, C = per[0]
        mref, mnew, cnt = ra, rb, list(C)
    else:
        mref = np.zeros(1); mnew = np.zeros(1); cnt = [1]
        for ra, rb, C in per:
            mref = (mref[:, None] + ra[None, :]).ravel()
            mnew = (mnew[:, None] + rb[None, :]).ravel()
            cnt = [x * y for x in cnt for y in C]
        mref = mref / len(per); mnew = mnew / len(per)
    g = 100.0 * (1.0 - mnew / mref)
    order = np.argsort(g, kind='stable')
    gs = g[order]
    cs = [cnt[i] for i in order]
    cum = []
    t = 0
    for c in cs:
        t += c
        cum.append(t)
    N = t

    def at(rank):  # 0-based rank among N ordered draws
        lo, hi = 0, len(cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] > rank:
                hi = mid
            else:
                lo = mid + 1
        return float(gs[lo])

    def pct(q):
        pos = q * (N - 1)
        fl = int(math.floor(pos)); ce = int(math.ceil(pos))
        vf, vc = at(fl), at(ce)
        frac = pos - fl
        near = int(np.round(pos))
        return {'linear': vf + (vc - vf) * frac, 'lower': vf, 'higher': vc,
                'nearest': at(near), 'midpoint': (vf + vc) / 2.0}
    return pct(0.025), pct(0.975), N


def main(argc: int, *argv: str) -> int:
    root, bundle, out_dir = argv[1:4]
    here = os.path.join(out_dir, 'work')
    raw = os.path.join(bundle, 'G14a_records', 'raw')
    data = {s: load(os.path.join(raw, f'g2_{s}_labels.jsonl')) for s in ['eth3d', 'arkv', 'av2']}
    seeds = list(range(20261225, 20261235))
    out = {'seeds': seeds, 'B': 1000}

    def summarize(name, d, ref_arm, new_arm, strata, do_exact=False, covered_only=False):
        ref = scene_means(d, ref_arm, covered_only=covered_only)
        new = scene_means(d, new_arm, covered_only=covered_only)
        arrs = as_arrays(ref, new, strata)
        g, mr, mn = gain_point(arrs)
        los, his = zip(*[boot(arrs, s) for s in seeds])
        res = {'places': [len(a) for a, b in arrs], 'M_ref': mr, 'M_new': mn,
               'ratio_new_over_ref': mn / mr, 'gain': g,
               'lo_mean': float(np.mean(los)), 'lo_sd': float(np.std(los, ddof=1)),
               'hi_mean': float(np.mean(his)), 'hi_sd': float(np.std(his, ddof=1))}
        if do_exact:
            lo, hi, N = exact(arrs)
            res['exact_lo'] = lo; res['exact_hi'] = hi; res['exact_N_draws'] = N
        out[name] = res
        print(name, json.dumps(res))

    E = data['eth3d']
    # sharing one size (L2 vs L1)
    summarize('share_arkv', data['arkv'], 'L1', 'L2', [['ARKitScenes-video']])
    summarize('share_eth3d_one_set', E, 'L1', 'L2', [['ETH3D-indoor', 'ETH3D-outdoor']], do_exact=True)
    summarize('share_eth3d_two_sets', E, 'L1', 'L2', [['ETH3D-indoor'], ['ETH3D-outdoor']], do_exact=True)
    summarize('share_av2', data['av2'], 'L1', 'L2', [['Argoverse2']])
    # covered-frames-only alternatives
    summarize('share_arkv_covered_only', data['arkv'], 'L1', 'L2', [['ARKitScenes-video']], covered_only=True)
    # labels from many views (L3 vs L1), per ETH3D half
    summarize('labels_eth3d_indoor', E, 'L1', 'L3', [['ETH3D-indoor']])
    summarize('labels_eth3d_outdoor', E, 'L1', 'L3', [['ETH3D-outdoor']])
    summarize('labels_arkv', data['arkv'], 'L1', 'L3', [['ARKitScenes-video']])
    summarize('labels_av2', data['av2'], 'L1', 'L3', [['Argoverse2']])
    # alternative reference for the many-view labels: L2 (sharing only)
    summarize('labels_vs_L2_eth3d_indoor', E, 'L2', 'L3', [['ETH3D-indoor']])
    summarize('labels_vs_L2_eth3d_outdoor', E, 'L2', 'L3', [['ETH3D-outdoor']])
    out['eth3d_scenes'] = {f: sorted({v['L1']['scene'] for v in E.values() if v['L1']['family'] == f})
                           for f in ['ETH3D-indoor', 'ETH3D-outdoor']}
    with open(os.path.join(here, 'gate2_out.json'), 'w') as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
