"""Runs LINES_SPEC.md on the public DIMED photos. usage: python run_lines.py <main|variants|models> <out.json>"""
import json, sys, time
import numpy as np
from core import Weights, analyse, all_subsets, prefixes

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
DRAWS, SEED = 2000, 0
MOGE, FG = ['moge2', 'moge3', 'metricanything_pointmap'], ['foundationgeo']
UNI, DP, DPM = ['unidepth_v2', 'unik3d'], ['depth_pro', 'depthpro2'], ['metricanything_depthmap']
wk = lambda x: [a+'_withK' for a in x]
SINGLE_K = {'Metric3D': ['metric3d_v2_vitg_withK'], 'Depth Anything 3': ['da3_metric_withK'], 'DepthVLM': ['depthvlm_withK']}
# lines per condition; `metric3d_v2` and `metricanything_depthmap` were always run WITH the true camera (dataset card, paper table 1)
LINES = {
    'main': {
        'K': {'MoGe': wk(MOGE+FG), 'Uni': wk(UNI), 'Depth Pro': wk(DP)+DPM, **SINGLE_K},
        'U': {'MoGe': MOGE+FG, 'Uni': UNI, 'Depth Pro': DP}},
    'variants': {
        'K_foundationgeo_own_line': {'MoGe': wk(MOGE), 'Uni': wk(UNI), 'Depth Pro': wk(DP)+DPM, **SINGLE_K, 'FoundationGeo': wk(FG)},
        'K_metricanything_depthmap_in_moge_line': {'MoGe': wk(MOGE+FG)+DPM, 'Uni': wk(UNI), 'Depth Pro': wk(DP), **SINGLE_K},
        'K_both_changes': {'MoGe': wk(MOGE)+DPM, 'Uni': wk(UNI), 'Depth Pro': wk(DP), **SINGLE_K, 'FoundationGeo': wk(FG)},
        'K_only_folders_named_withK': {'MoGe': wk(MOGE+FG), 'Uni': wk(UNI), 'Depth Pro': wk(DP), **SINGLE_K},
        'K_metric3d_plain_run_vitl': {'MoGe': wk(MOGE+FG), 'Uni': wk(UNI), 'Depth Pro': wk(DP)+DPM, **SINGLE_K, 'Metric3D': ['metric3d_v2']},
        'K_extra_without_depthvlm': {'MoGe': wk(MOGE+FG), 'Uni': wk(UNI), 'Depth Pro': wk(DP)+DPM, 'Metric3D': SINGLE_K['Metric3D'], 'Depth Anything 3': SINGLE_K['Depth Anything 3']},
        'U_foundationgeo_own_line': {'MoGe': MOGE, 'Uni': UNI, 'Depth Pro': DP, 'FoundationGeo': FG},
        'U_all_folders_without_withK_NOT_camera_free': {'MoGe': MOGE+FG, 'Uni': UNI, 'Depth Pro': DP+DPM, 'Metric3D': ['metric3d_v2']}}}
FIRST = {'MoGe': 'moge2', 'Uni': 'unidepth_v2', 'Depth Pro': 'depthpro2', 'Metric3D': 'metric3d_v2', 'Depth Anything 3': 'da3_metric', 'DepthVLM': 'depthvlm', 'FoundationGeo': 'foundationgeo'}
MODELS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2']


def one_member(name, runs):
    if name == 'Metric3D':
        return runs[0]
    pick = [r for r in runs if r in (FIRST[name], FIRST[name]+'_withK')]
    assert len(pick) == 1, (name, runs)
    return pick[0]


def main(argc, *argv):
    part, out = argv[1], argv[2]
    z = np.load('e.npz'); runs = z['runs'].tolist(); E, sets, places = z['E'], z['sets'], z['places']
    assert np.isfinite(E).all()          # every photo is present for every one of the 44 runs
    W = Weights(sets, places, DRAWS, SEED, SETS)
    col = lambda rs: E[:, [runs.index(r) for r in rs]].mean(1)
    res = {'draws': DRAWS, 'seed': SEED, 'photos': len(E), 'photos_per_set': {s: len(W.idx[s]) for s in SETS}, 'places_per_set': {s: len(W.n[s]) for s in SETS}}
    t = time.time()
    if part == 'models':
        for cond in 'KU':
            names = wk(MODELS) if cond == 'K' else MODELS
            L = np.stack([col([r]) for r in names], 1)
            res[cond] = {'models_in_order': names, 'frozen_order': analyse(L, W, prefixes(5)), 'extra_all_subsets': analyse(L, W, all_subsets(5))}
    else:
        for cond, lines in LINES[part].items():
            a = np.stack([col(v) for v in lines.values()], 1)
            pick = {k: one_member(k, v) for k, v in lines.items()}
            b = np.stack([col([v]) for v in pick.values()], 1)
            res[cond] = {'lines': lines, 'one_member': pick, 'line_average': analyse(a, W, all_subsets(a.shape[1])), 'one_member_per_line': analyse(b, W, all_subsets(b.shape[1]))}
            print(cond, round(time.time()-t, 1), 's', flush=True)
    json.dump(res, open(out, 'w'), indent=1)
    print(part, 'done', round(time.time()-t, 1), 's')
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
