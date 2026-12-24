"""R1.0b (post hoc, written after seeing R1.0): try to explain away the cross-lineage averaging gain.

a) bias cancellation: compare per-set standard deviations (bias removed) as well as mean |e|
b) focal error: repeat with ground-truth intrinsics supplied to every model
c) any averaging helps: average different sizes of ONE lineage instead
d) dependence on one member or one set: all subsets of the five lineages, leave-one-member-out
e) lower bound on RGB-reducible scale error of MoGe-2
usage: python r10b_attack.py <dimed dir> <out.json>
"""
import itertools
import json
import sys

import numpy as np

import r10_dimed as d

SAME = {'moge2 s/b/l': ['moge2_vits', 'moge2_vitb', 'moge2'], 'unidepth s/b/l': ['unidepth_v2_vits', 'unidepth_v2_vitb', 'unidepth_v2'],
        'unik3d s/b/l': ['unik3d_vits', 'unik3d_vitb', 'unik3d'], 'depthpro2 s/b/l/h': ['depthpro2_s', 'depthpro2_b', 'depthpro2', 'depthpro2_h'],
        'moge family': ['moge2', 'moge3', 'metricanything_pointmap']}


def main(argc, *argv):
    root = argv[1]; res = {}
    names = sorted(set(d.ARCH) | {x for v in SAME.values() for x in v})
    for reg in ('U', 'K'):
        L = {a: d.load(root, a+('_withK' if reg == 'K' else '')) for a in names}
        keys = sorted(set.intersection(*[set(v) for v in L.values()])); ds = np.array([k[0] for k in keys])
        E = {a: np.array([L[a][k][0] for k in keys]) for a in names}
        rel = {a: np.array([L[a][k][1] for k in keys]) for a in names}; al = {a: np.array([L[a][k][2] for k in keys]) for a in names}
        mae = lambda x: float(np.mean([np.abs(x[ds == s]).mean() for s in d.SETS]))
        sd = lambda x: float(np.sqrt(np.mean([x[ds == s].var() for s in d.SETS])))
        bias = lambda x: float(np.mean([abs(x[ds == s].mean()) for s in d.SETS]))
        row = lambda x: dict(mae=mae(x), sd_within_set=sd(x), mean_abs_set_bias=bias(x))
        r = {a: row(E[a]) for a in names}
        r['equal5'] = row(np.mean([E[a] for a in d.DISTINCT], 0)); r['median5'] = row(np.median([E[a] for a in d.DISTINCT], 0))
        r['equal8'] = row(np.mean([E[a] for a in d.ARCH], 0))
        for n, v in SAME.items():
            r['avg '+n] = dict(row(np.mean([E[a] for a in v], 0)), best_member=min(mae(E[a]) for a in v))
        r['subsets5'] = {'+'.join(c): mae(np.mean([E[a] for a in c], 0)) for k in range(2, 6) for c in itertools.combinations(d.DISTINCT, k)}
        # approximate raw AbsRel of MoGe-2 geometry with a replaced scale: |exp(e) - 1| combined with aligned residual is an upper bound
        ub = lambda x: float(np.mean([(np.abs(np.expm1(x))+np.exp(x)*al['moge2'])[ds == s].mean() for s in d.SETS]))
        r['raw_rel_moge2'] = float(np.mean([rel['moge2'][ds == s].mean() for s in d.SETS]))
        r['raw_rel_upper_bound'] = dict(moge2=ub(E['moge2']), equal5=ub(np.mean([E[a] for a in d.DISTINCT], 0)))
        res[reg] = r
        print('==', reg, len(keys))
        for n, v in r.items():
            if isinstance(v, dict) and 'mae' in v:
                print(f'{n:28s}', {k: round(x, 3) for k, x in v.items()})
        print('subsets', {k: round(v, 3) for k, v in sorted(r['subsets5'].items(), key=lambda t: t[1])[:8]}, 'worst pair', round(max(r['subsets5'].values()), 3))
        print('raw rel', r['raw_rel_moge2'], r['raw_rel_upper_bound'])
    json.dump(res, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
