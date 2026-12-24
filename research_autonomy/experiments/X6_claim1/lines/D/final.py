"""Main and corrected line tables, ten blocks of 2,000 draws put together. usage: python final.py <condition> | list. Uses agent A's core (agent B's code gives the same numbers, see cross.py)."""
import json, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, '/private/tmp/claude-501/s/926784174036/scratchpad/lines_A')
import numpy as np
import core

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
BLOCKS = 10
w = lambda *x: [a+'_withK' for a in x]
M3, FG, UNI, DP, DPM = ('moge2', 'moge3', 'metricanything_pointmap'), ('foundationgeo',), ('unidepth_v2', 'unik3d'), ('depth_pro', 'depthpro2'), ['metricanything_depthmap']
S = {'Metric3D': ['metric3d_v2_vitg_withK'], 'Depth Anything 3': w('da3_metric'), 'DepthVLM': w('depthvlm')}
T = {
    'K_main': {'MoGe': w(*M3, *FG), 'Uni': w(*UNI), 'Depth Pro': w(*DP)+DPM, **S},
    'U_main': {'MoGe': [*M3, *FG], 'Uni': [*UNI], 'Depth Pro': [*DP]},
    'K_corr_maker': {'MoGe': w(*M3)+DPM, 'Uni': w(*UNI), 'Depth Pro': w(*DP), **S, 'FoundationGeo': w(*FG)},          # maker counts: Li Auto's depth map goes with its point map (A "both changes", B "srcB")
    'K_corr_own': {'MoGe': w(*M3), 'Uni': w(*UNI), 'Depth Pro': w(*DP), **S, 'FoundationGeo': w(*FG), 'MetricAnything depth map': DPM},   # agent C's table
    'U_corr': {'MoGe': [*M3], 'Uni': [*UNI], 'Depth Pro': [*DP], 'FoundationGeo': [*FG]},
}
ONE = {'MoGe': 'moge2', 'Uni': 'unidepth_v2', 'Depth Pro': 'depthpro2'}
FROZEN = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2']


def data():
    z = np.load('/private/tmp/claude-501/s/926784174036/scratchpad/lines_A/e.npz'); r = z['runs'].tolist()
    return z['E'], z['sets'], z['places'], (lambda rs: z['E'][:, [r.index(q) for q in rs]].mean(1))


def matrices(cond, col):
    if cond.endswith('models'):
        L = np.stack([col([m+('_withK' if cond[0] == 'K' else '')]) for m in FROZEN], 1)
        return {'frozen_order': (L, 'prefix'), 'all_subsets': (L, 'all')}
    a = np.stack([col(v) for v in T[cond].values()], 1)
    b = np.stack([col([next(r for r in v if r.replace('_withK', '') == ONE[n]) if n in ONE else v[0]]) for n, v in T[cond].items()], 1)
    return {'line_average': (a, 'all'), 'one_member': (b, 'all')}


def raw(x):
    x = np.asarray(x); lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return {'value': float(x[0]), 'lo': float(lo), 'hi': float(hi), 'x': x[1:].astype(np.float32)}


def join(p):
    if isinstance(p[0], dict) and 'x' in p[0]:
        x = np.concatenate([q['x'] for q in p]); lo, hi = np.percentile(x, [2.5, 97.5]); e = [q['hi'] for q in p]
        o = {'value': p[0]['value'], 'lo': float(lo), 'hi': float(hi), 'upper_end_over_blocks': [min(e), max(e)]}
        if 'flat' in p[0]:
            o['flat'] = bool(hi < 3)
        return o
    if isinstance(p[0], dict):
        return {k: join([q[k] for q in p]) for k in p[0]}
    if isinstance(p[0], list):
        return [join(list(q)) for q in zip(*p)]
    return p[0]


def main(argc, *argv):
    core.ci = raw; t = time.time(); cond = argv[1]; E, sets, places, col = data(); M = matrices(cond, col); parts = {k: [] for k in M}
    for b in range(BLOCKS):
        W = core.Weights(sets, places, 2000, 5000+b, SETS)
        for k, (L, how) in M.items():
            parts[k].append(core.analyse(L, W, core.all_subsets(L.shape[1]) if how == 'all' else core.prefixes(L.shape[1])))
        del W
    out = {k: join(v) for k, v in parts.items()}; out['draws'] = 2000*BLOCKS; out['lines'] = T.get(cond)
    json.dump(out, open(f'final_{cond}.json', 'w')); print(cond, round(time.time()-t, 1), 's')
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
