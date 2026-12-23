"""Capacity extrapolation (shared-bias-1, error-model-1, other-fields-3): new = base + k*(z_large - z_small).
usage: python test.py dev | judge"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
LIN = {'moge2': ('moge2', 'moge2_vits'), 'unidepth': ('unidepth_v2', 'unidepth_v2_vits'),
       'unik3d': ('unik3d', 'unik3d_vits'), 'dp2': ('depthpro2', 'depthpro2_s')}
THREE = ['moge2', 'unidepth', 'unik3d']
GRID = np.round(np.arange(-0.5, 2.0001, 0.01), 2)
CGRID = np.round(np.arange(-0.3, 0.3001, 0.001), 3)


class Data:
    def __init__(self, K=False):
        suf = '_withK' if K else ''
        runs = sorted(set(lib.ENS) | {r for p in LIN.values() for r in p})
        P = {r: lib.published(r+suf) for r in runs}
        all_keys = sorted(set().union(*[set(P[m]) for m in lib.ENS]))
        self.keys = [k for k in all_keys if all(k in P[m] for m in lib.ENS)]
        self.dropped_base = len(all_keys)-len(self.keys)
        self.z = {r: np.array([P[r].get(k, np.nan) for k in self.keys]) for r in runs}
        H = lib.half_map()
        self.half = np.array([H[k[:2]] for k in self.keys])
        self.set = np.array([k[0] for k in self.keys])
        self.missing = {r: int(np.isnan(v).sum()) for r, v in self.z.items()}

    # bases and differences (truth cancels in a difference of e)
    def ens(self):
        return np.mean([self.z[m] for m in lib.ENS], 0)

    def large3(self):
        return np.mean([self.z[LIN[l][0]] for l in THREE], 0)

    def d(self, l):
        return self.z[LIN[l][0]]-self.z[LIN[l][1]]

    def d3(self):
        return np.mean([self.d(l) for l in THREE], 0)

    def d_unrelated_small(self):   # Depth Pro 2 S (other lineage) in place of each small sibling
        return np.mean([self.z[LIN[l][0]]-self.z['depthpro2_s'] for l in THREE], 0)

    def d_cross(self):             # two different lineages of unequal accuracy, strong minus weak
        return self.z['unik3d']-self.z['unidepth_v2']

    def d_shuffled(self, d, seed=0):
        out = d.copy(); rng = np.random.default_rng(seed)
        for s in SETS:
            for h in ('dev', 'judge'):
                i = np.where((self.set == s) & (self.half == h))[0]
                out[i] = d[rng.permutation(i)]
        return out


def apply(base, d, k):
    n = base+k*d
    return np.where(np.isfinite(n), n, base)


def macro_by_set(D, v, mask):
    """mean |v| per scene, then per set."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in np.where(mask)[0]:
        by[D.keys[i][0]][D.keys[i][1]].append(abs(v[i]))
    return {s: float(np.mean([np.mean(x) for x in S.values()])) for s, S in by.items()}


def fit(D, base, d, grid=GRID, shift=False):
    """Per held-out set: strength minimising macro |e| on the DEV half of the other six sets."""
    dev = D.half == 'dev'; out = {}
    # one table of per-set scores for every grid value
    T = [macro_by_set(D, base+g if shift else apply(base, d, g), dev) for g in grid]
    for s in SETS:
        sc = [np.mean([t[q] for q in SETS if q != s]) for t in T]
        out[s] = float(grid[int(np.argmin(sc))])
    return out


def new_values(D, base, d, ks, shift=False):
    k = np.array([ks[s] for s in D.set])
    return base+k if shift else apply(base, d, k)


def as_dict(D, v, half, raw=None):
    return {D.keys[i]: float(v[i]) for i in np.where(D.half == half)[0]}


def arms(D):
    """name -> (base, new, strengths). NaN differences keep the base (counted as failures by lib.compare)."""
    ens, l3, d3 = D.ens(), D.large3(), D.d3()
    out = {}

    def add(name, base, d, ks=None, grid=GRID, shift=False):
        ks = fit(D, base, d, grid, shift) if ks is None else ks
        new = new_values(D, base, d, ks, shift)
        if not shift:   # keep NaN where the method cannot run, so that failures are counted
            new = np.where(np.isfinite(d), new, np.nan)
        out[name] = (base, new, ks)
        return ks

    half = {s: 0.5 for s in SETS}
    kens = add('ens_primary', ens, d3)
    add('ens_w0.5', ens, d3, half)
    kl3 = add('large3_primary', l3, d3)
    for l in LIN:
        z = D.z[LIN[l][0]]
        add(f'single_{l}_pooledk', z, D.d(l), kens)
        add(f'single_{l}_ownk', z, D.d(l))
    # controls
    add('ctl_unrelated_small', ens, D.d_unrelated_small())
    add('ctl_cross_lineage', ens, D.d_cross())
    add('ctl_const_shift', ens, None, grid=CGRID, shift=True)
    add('ctl_shuffled_delta', ens, D.d_shuffled(d3))
    seven = np.mean([D.z[m] for m in lib.ENS]+[D.z[LIN[l][1]] for l in THREE], 0)
    out['ctl_small_positive_7avg'] = (ens, seven, None)
    add('ctl_const_shift_large3', l3, None, grid=CGRID, shift=True)
    add('ctl_unrelated_small_large3', l3, D.d_unrelated_small())
    add('ctl_cross_lineage_large3', l3, D.d_cross())
    out['ctl_small_positive_6avg_large3'] = (l3, np.mean([D.z[n] for l in THREE for n in LIN[l]], 0), None)
    # other-fields-3: small models swapped between lineages (on single models; the 3-lineage mean is unchanged by a swap)
    for l, o in zip(THREE, THREE[1:]+THREE[:1]):
        add(f'ctl_swapped_small_{l}', D.z[LIN[l][0]], D.z[LIN[l][0]]-D.z[LIN[o][1]], kens)
    return out


def stats(D, half):
    """Slope of mean |e| at k=0 (negative favours extrapolation), error correlation, set bias signs."""
    mask = D.half == half; out = {}

    def per_set(v):
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for i in np.where(mask & np.isfinite(v))[0]:
            by[D.keys[i][0]][D.keys[i][1]].append(v[i])
        return {s: float(np.mean([np.mean(x) for x in by[s].values()])) for s in SETS}

    out['slope'] = {n: per_set(np.sign(b)*d) for n, b, d in [('ens', D.ens(), D.d3()), ('large3', D.large3(), D.d3())]+[(l, D.z[LIN[l][0]], D.d(l)) for l in LIN]}
    for l, (L, S) in LIN.items():
        a, b = D.z[L], D.z[S]; ok = mask & np.isfinite(a) & np.isfinite(b)
        rs = {s: float(np.corrcoef(a[ok & (D.set == s)], b[ok & (D.set == s)])[0, 1]) for s in SETS}
        ba, bb = per_set(a), per_set(b)
        out[l] = dict(corr_within_set=rs, corr_mean=float(np.mean(list(rs.values()))), bias_large=ba, bias_small=bb,
                      sign_agree=int(sum(np.sign(ba[s]) == np.sign(bb[s]) for s in SETS)))
    return out


def main(argc, *argv):
    half = argv[1]
    D = Data(); A = arms(D)
    res = dict(half=half, images=int((D.half == half).sum()), dropped_no_base=D.dropped_base, missing=D.missing,
               scenes={s: len({k[1] for k, h in zip(D.keys, D.half) if h == half and k[0] == s}) for s in SETS},
               n_images={s: int(((D.set == s) & (D.half == half)).sum()) for s in SETS},
               k={n: v[2] for n, v in A.items()}, arms={}, stats=stats(D, half))
    for n, (base, new, ks) in A.items():
        if half == 'judge' and n == 'single_dp2_pooledk':   # not needed by any kill rule
            continue
        b, nn = as_dict(D, base, half), as_dict(D, new, half)
        if half == 'judge':
            # one judge look per idea for its registered arm; further arms are required arms or controls, labelled as such
            ideas = {'ens_primary': ['shared-bias-1', 'error-model-1'], 'large3_primary': ['other-fields-3']}
            if n in ideas:
                for idea in ideas[n]:
                    r = lib.judge(idea, b, nn, f'primary: {n}')
            else:
                r = lib.judge('capacity-family', b, nn, ('control: ' if n.startswith('ctl') else 'required arm: ')+n)
        else:
            r = lib.compare(b, nn)
        res['arms'][n] = r
    # true intrinsics (error-model-1 step 4), same procedure refitted on the K runs
    DK = Data(K=True)   # secondary diagnostic, dev only (no judge look)
    for n, base, d in ([] if half == 'judge' else [('K_ens', DK.ens(), DK.d3()), ('K_large3', DK.large3(), DK.d3())]):
        ks = fit(DK, base, d); new = np.where(np.isfinite(d), new_values(DK, base, d, ks), np.nan)
        b, nn = as_dict(DK, base, half), as_dict(DK, new, half)
        res['k'][n] = ks
        res['arms'][n] = lib.compare(b, nn)
    json.dump(res, open(HERE/f'result_{half}.json', 'w'), indent=1)
    print(half, 'images', res['images'], 'scenes', res['scenes'], 'n', res['n_images'], 'missing', {k: v for k, v in D.missing.items() if v}, 'dropped', D.dropped_base)
    for n, r in res['arms'].items():
        m = r['macro']
        worse = [s for s, f in r['families'].items() if f['gain_pct'] < -5]
        print(f"{n:32s} base {m['base']:.4f} new {m['new']:.4f} gain {m['gain_pct']:6.1f} [{m['ci'][0]:.1f},{m['ci'][1]:.1f}] fail {r['failures']} worse>5% {worse}")
        print('     ', ' '.join(f"{s}:{r['families'][s]['gain_pct']:.1f}" for s in SETS))
    for n, k in res['k'].items():
        print('k', n, None if k is None else [k[s] for s in SETS])
    for n, v in res['stats']['slope'].items():
        print('slope', n, {s: round(x, 4) for s, x in v.items()}, 'n_neg', sum(x < 0 for x in v.values()))
    for l in LIN:
        v = res['stats'][l]
        print(l, 'corr', round(v['corr_mean'], 2), 'sign_agree', v['sign_agree'])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
