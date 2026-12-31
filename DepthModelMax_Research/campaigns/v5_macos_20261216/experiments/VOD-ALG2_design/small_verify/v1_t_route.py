"""Verifier V1 (SMALL): T-route rates recomputed with the campaign's own alloc.item_options / alloc.solve_mckp
(independent of SMALL's dp_simple). Read-only inputs, CPU, no GT."""
import json, sys
import numpy as np

sys.path.insert(0, '/Users/Shared/Code/Projects/VisualOdometry')
from research_reset.vodepth import alloc as A  # noqa: E402

EXP = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small_verify/'
RANK0 = 191_122_432


def load(d):
    s = json.load(open(EXP + d + '/spectra.json'))
    its = []
    for it in s['items']:
        opts = A.item_options(it['out'], it['inp'], np.asarray(it['sigma2'], np.float64), it['N'])
        its.append(dict(pair=it['pair'], matrix=it['matrix'], opts=opts, N=it['N']))
    return its


def solve(its, B):
    costs = [[o['cost'] for o in it['opts']] for it in its]
    gains = [[o['gain'] for o in it['opts']] for it in its]
    r = A.solve_mckp(costs, gains, B)
    lam = sum(it['opts'][c]['rho'] for it, c in zip(its, r['choice']))
    ch = [it['opts'][c]['choice'] for it, c in zip(its, r['choice'])]
    return lam, r['cost'], ch


def uniform(its, r):
    lam = cost = 0
    for it in its:
        o = it['opts'][min(r, len(it['opts']) - 2)]
        lam += o['rho']; cost += o['cost']
    return lam, cost


def main(argc, *argv):
    out = {}
    ps = load('VOD-E020_wf_ps')
    mc = load('VOD-E020_wf_meanc')
    out['rank0_ps'] = sum(it['opts'][0]['rho'] for it in ps)
    out['rank0_meanC'] = sum(it['opts'][0]['rho'] for it in mc)
    out['u101_ps'] = uniform(ps, 101)
    out['u101_meanC'] = uniform(mc, 101)
    print('rank0 ps %.4f meanC %.4f; uniform r101 ps %.4f meanC %.4f (cost %d)' % (
        out['rank0_ps'], out['rank0_meanC'], out['u101_ps'][0], out['u101_meanC'][0], out['u101_ps'][1]))
    rm = json.load(open(EXP + 'VOD-E020_wf_ps/rank_map.json'))
    lam, cost, ch = solve(ps, 29_786_112)
    ref = [rm['pairs'][it['pair']][it['matrix']] for it in ps]
    print('wf@29,786,112: Lambda %.5f cost %d trunk %d ; identical to E020 rank_map: %s' % (
        lam, cost, RANK0 + cost, [str(a) for a in ch] == [str(b) for b in ref]))
    out['wf_T2'] = (lam, cost)
    rows = []
    for label, B in [('rank0', 0), ('195M', 195_000_000 - RANK0), ('198.86M', 7_740_000), ('200M', 200_000_000 - RANK0),
                     ('205M', 205_000_000 - RANK0), ('210M', 210_000_000 - RANK0), ('215M', 215_000_000 - RANK0),
                     ('H180 B_T', 26_120_192), ('T2', 29_786_112), ('H200 B_T', 34_316_288), ('B 35.76M', 35_760_000),
                     ('H221 B_T 46.55M', 46_550_000), ('B 49M', 49_000_000)]:
        lam, cost, ch = solve(ps, B)
        n_unt = sum(1 for c in ch if c == 'untie')
        unties = [f"{it['pair']}:{it['matrix']}" for it, c in zip(ps, ch) if c == 'untie']
        rows.append(dict(label=label, B=B, cost=cost, trunk=RANK0 + cost, Lambda=lam, n_untie=n_unt, unties=unties))
        print('%-16s B %10d cost %10d trunk %11d Lambda %.4f unties %d %s' % (label, B, cost, RANK0 + cost, lam, n_unt,
                                                                            unties))
    out['rows'] = rows
    # slope dLambda/dB per M on the stated intervals
    for a, b in ((3.5e6, 8.9e6), (23.9e6, 29.8e6), (33e6, 35.8e6)):
        la = solve(ps, int(a))[0]; lb = solve(ps, int(b))[0]
        print('slope on [%.1f, %.1f]M: %.4f per M' % (a / 1e6, b / 1e6, (la - lb) / ((b - a) / 1e6)))
    # where Lambda crosses 1.5558 (meanC calibration Lambda)
    lo, hi = 0, 29_786_112
    while hi - lo > 4096:
        mid = (lo + hi) // 2
        if solve(ps, mid)[0] > 1.5558:
            lo = mid
        else:
            hi = mid
    print('Lambda_wf = 1.5558 at B ~ %d (trunk %d)' % (hi, RANK0 + hi))
    out['cross_meanC'] = hi
    # pair 17-18 fc1 item example
    it = [i for i in ps if i['pair'] == '17-18' and i['matrix'] == 'fc1'][0]
    o = {x['choice']: x for x in it['opts']}
    print('17-18 fc1: N %.1f rho0 %.4f rho101 %.4f (cost %d) rho206 %.4f (cost %d); per M %.4f' % (
        it['N'], o[0]['rho'], o[101]['rho'], o[101]['cost'], o[206]['rho'], o[206]['cost'],
        (o[101]['rho'] - o[206]['rho']) / ((o[206]['cost'] - o[101]['cost']) / 1e6)))
    json.dump(out, open(OUT + 'v1_t_route.json', 'w'), indent=1, default=str)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
