"""S1: marginal value of trunk bytes for the ps water-fill (MEASURED spectra VOD-E020_wf_ps, in48).
Reproduces the E020 optimum, then re-solves the MCKP at budget B0 + delta to price a freed block-set."""
import json, sys, time
import numpy as np
sys.path.insert(0, '/Users/Shared/Code/Projects/VisualOdometry')
from research_reset.vodepth import alloc as A, tying as T

def main(argc, *argv):
    head, recs = A.load_spectra('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E020_wf_ps/spectra.json')
    shapes = T.matrix_shapes(1024, 4096)
    opts = []
    items = []
    for r in recs:
        o, i = shapes[r['matrix']]
        opts.append(A.item_options(o, i, r['sigma2'], r['N']))
        items.append((r['pair'], r['matrix']))
    costs = [[x['cost'] for x in os_] for os_ in opts]
    gains = [[x['gain'] for x in os_] for os_ in opts]
    obj0 = sum(os_[0]['rho'] for os_ in opts)
    B0 = 29786112
    out = dict(obj0=obj0, rows=[])
    for delta in [0, -6291456, -3145728, 1048576, 3145728, 6291456, 12582912, 25165824, 37748736]:
        t0 = time.time()
        dp = A.solve_mckp(costs, gains, B0 + delta, 2048, 10**6)
        out['rows'].append(dict(delta=delta, budget=B0 + delta, objective=obj0 - dp['value'], cost=dp['cost'], s=time.time() - t0))
        print(out['rows'][-1], flush=True)
    # per-matrix-type objective contributions at B0
    dp = A.solve_mckp(costs, gains, B0, 2048, 10**6)
    per = {}
    for it, os_, k in zip(items, opts, dp['choice']):
        per.setdefault(it[1], 0.0); per[it[1]] += os_[k]['rho']
    out['per_matrix_B0'] = per
    # lagrange multiplier at B0: slope of objective vs budget (finite differences)
    json.dump(out, open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/out/s1_marginal.json', 'w'), indent=1)
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
