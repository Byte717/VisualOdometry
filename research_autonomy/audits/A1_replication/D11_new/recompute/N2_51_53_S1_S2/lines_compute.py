"""c, c_place, truth scatter, RMSE cut vs better line, per set and condition; place bootstrap or exact."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from data import *
from lib import *
from linedata import line_places

def stats_all(W, a, b):
    cov, va, vb = cov_var(W, a, b)
    with np.errstate(invalid='ignore', divide='ignore'):
        cp = 2 * cov / (va + vb)
    return {
        'c': c_stat(W, a, b),
        'c_place': cp,
        'rmse_cut': rmse_cut_vs_better(W, a, b),
        'feasible': (cov <= np.minimum(va, vb)).astype(float),   # truth scatter needed <= steadier line's scatter
        'feasible_nondeg': np.where((va > 0) & (vb > 0), (cov <= np.minimum(va, vb)).astype(float), np.nan),
    }

def one_set(setname, cond, grouping='t4', rellis_file='rellis', exact_max=10, do_int=True):
    a, b, n = line_places(setname, cond, grouping, rellis_file)
    P = stats_all(point_w(n), a, b)
    ma, mb = a.mean(), b.mean()
    cov, va, vb = cov_var(point_w(n), a, b)
    res = {'n_places': n, 'mean_a': float(ma), 'mean_b': float(mb),
           'rmse_a': float(np.sqrt((a * a).mean())), 'rmse_b': float(np.sqrt((b * b).mean())),
           'rmse_avg': float(np.sqrt((((a + b) / 2) ** 2).mean())),
           'truth_scatter_needed': float(np.sqrt(max(cov[0], 0))), 'scatter_steadier': float(np.sqrt(min(va[0], vb[0]))),
           'point': {k: float(v[0]) for k, v in P.items()}}
    if not do_int:
        return res
    if n <= exact_max:
        W, cnts = exact_weights(n)
        S = stats_all(W, a, b)
        res['exact'] = True
        res['int'] = {}
        for k in ['c', 'c_place', 'rmse_cut']:
            lo, hi = exact_interval(S[k], cnts)
            res['int'][k] = {'lo_alts': lo, 'hi_alts': hi, 'lo': lo['linear'], 'hi': hi['linear']}
        tot = cnts.sum()
        res['feasible_frac'] = float((S['feasible'] * cnts).sum() / tot)
        ok = ~np.isnan(S['feasible_nondeg'])
        res['feasible_frac_nondeg'] = float((S['feasible_nondeg'][ok] * cnts[ok]).sum() / cnts[ok].sum())
        # also bootstrap for reference
    res['boot'] = {}
    fr = []; frn = []
    acc = {k: ([], []) for k in ['c', 'c_place', 'rmse_cut']}
    for s in SEEDS:
        rng = np.random.default_rng(s)
        W = boot_weights(n, rng)
        S = stats_all(W, a, b)
        for k in acc:
            acc[k][0].append(np.nanpercentile(S[k], 2.5)); acc[k][1].append(np.nanpercentile(S[k], 97.5))
        fr.append(np.mean(S['feasible'])); frn.append(np.nanmean(S['feasible_nondeg']))
    for k in acc:
        res['boot'][k] = seeds_summary(*acc[k])
    res['boot']['feasible_frac'] = {'mean': float(np.mean(fr)), 'sd': float(np.std(fr, ddof=1))}
    res['boot']['feasible_frac_nondeg'] = {'mean': float(np.mean(frn)), 'sd': float(np.std(frn, ddof=1))}
    if 'exact' not in res:
        res['exact'] = False
        res['int'] = {k: {'lo': res['boot'][k]['lo'], 'hi': res['boot'][k]['hi']} for k in acc}
        res['feasible_frac'] = res['boot']['feasible_frac']['mean']
        res['feasible_frac_nondeg'] = res['boot']['feasible_frac_nondeg']['mean']
    return res

def main(argc, *argv):
    out = {}
    ALL10 = SETS7 + SETS3
    jobs = [('cutU', 't4', ALL10, True), ('cutK', 't4', ALL10, True), ('wholeU', 't4', SETS7, True),
            ('wholeK', 't4', SETS7, True), ('cutU', 'real', SETS7, False), ('wholeU', 'real', SETS7, False),
            ('cutK', 'real', SETS7, False)]
    for cond, grouping, sets, do_int in jobs:
        key = cond + '/' + grouping
        out[key] = {}
        for s in sets:
            out[key][s] = one_set(s, cond, grouping, do_int=do_int)
            print(key, s, out[key][s]['n_places'], round(out[key][s]['point']['c_place'], 3), flush=True)
    # RELLIS alternative file
    out['cutU/t4/rellis_nocomp'] = {'RELLIS-3D': one_set('RELLIS-3D', 'cutU', rellis_file='rellis_nocomp')}
    out['cutK/t4/rellis_nocomp'] = {'RELLIS-3D': one_set('RELLIS-3D', 'cutK', rellis_file='rellis_nocomp')}
    json.dump(out, open(__import__('os').path.dirname(__file__) + '/lines_out.json', 'w'), indent=1)
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
