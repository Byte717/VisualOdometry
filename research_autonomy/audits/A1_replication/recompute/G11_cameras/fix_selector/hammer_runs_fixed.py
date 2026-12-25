"""A1 fix of L651 (HAMMER, 'all 23 published runs with the true camera'): true-camera runs defined as in
section 3.2 and S1 of the paper (Metric3D v2, Depth Anything 3, DepthVLM and MetricAnything's depth-map
model are had only with the true camera), not by the '_withK' suffix. In the DIMED npz two of these carry
no suffix: metric3d_v2 and metricanything_depthmap. Weighting as in the first version: 7 HAMMER scenes equal."""
import json
import numpy as np


def main(argc: int, *argv: str) -> int:
    R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
    z = np.load(R + 'results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    E, runs, ds, pl = z['E'], [str(r) for r in z['runs']], z['ds'], z['pl']
    withk = [r for r in runs if r.endswith('_withK')]
    k_only_unsuffixed = ['metric3d_v2', 'metricanything_depthmap']
    h = ds == 'HAMMER'
    places = sorted(set(pl[h]))

    def place_mean(r):
        e = E[h, runs.index(r)]
        return float(np.mean([e[pl[h] == q].mean() for q in places]))
    allk = withk + k_only_unsuffixed
    vals = {r: place_mean(r) for r in allk + ['metric3d_v2', 'moge2', 'moge2_withK']}
    both = [r for r in withk if r[:-6] in runs]                       # moge2_withK + the 18
    four = ['metric3d_v2', 'da3_metric_withK', 'depthvlm_withK', 'metricanything_depthmap']
    sets = {'A_paper_reading_19_plus_four_models': both + four,
            'B_all_true_camera_runs': allk,
            'C_first_version_suffix_only': withk}
    out = {'n_both': len(both), 'four_models': four, 'unsuffixed_unknown_camera_check': {
        'metric3d_v2_HAMMER': vals['metric3d_v2'], 'metricanything_depthmap_HAMMER': vals['metricanything_depthmap'],
        'moge2_U_HAMMER': vals['moge2'], 'moge2_K_HAMMER': vals['moge2_withK']}}
    for k, s in sets.items():
        v = np.array([vals[r] for r in s])
        out[k] = dict(n=len(s), n_positive=int((v > 0).sum()), min=float(v.min()), argmin=s[int(v.argmin())],
                      median=float(np.median(v)))
    json.dump(out, open('hammer_runs_fixed.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
