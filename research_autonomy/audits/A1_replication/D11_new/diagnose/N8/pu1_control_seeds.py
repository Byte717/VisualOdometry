"""Diagnosis N8 (M756.2/.5/.6/.7/.9): rerun PU1's own positive control (pu_lib.control) in memory, nothing written outside this folder.
Plant seed 7 = the registered run; seeds 8..(7+K) show the Monte Carlo spread of one set of 200 plants. Calibration is redone per seed (as the source does)."""
import json, os, sys
PU = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/place_units'
sys.path.insert(0, PU)
import numpy as np
import pu_lib as L
import pu_run as R

MIRROR = L.mirror_paths(L.DEFAULT_MIRROR)


def units_for(s, tree):
    npz = f'{tree}/results/dimed_errors/errors_44runs.npz'
    idx, fn, lines = R.photos(tree, s)
    b0 = L.PAPER_B[s]
    bs = R.bstar(MIRROR, s)
    if s == 'NYUv2':
        real, _ = R.labels_of('NYUv2', R.rooms_spec(MIRROR), npz, fn); rn = 'rooms'
    else:
        real, _ = R.labels_of('DDAD', R.scenes_spec(), npz, fn); rn = 'scenes'
    units = {f'paper //{b0}': idx//b0, rn: real, f'2x //{2*b0}': idx//(2*b0), f'4x //{4*b0}': idx//(4*b0), f'B* //{bs}': idx//bs}
    if s == 'DDAD':   # drives_spec without its git check (no git in this diagnosis); sha compared with the registered record instead
        dspec = dict(R.scenes_spec(), kind='drives', file=L.SCENE_DRIVES, sha256=L.sha256(L.SCENE_DRIVES), rule=L.DRIVE_GROUPS)
        units['drive groups'], _ = R.labels_of('DDAD', dspec, npz, fn)
    return idx, real, lines, units


def main(argc: int, *argv: str) -> int:
    K = int(argv[1]) if argc > 1 else 40
    tree = R.need_mirror(MIRROR)['tree']
    out = {}
    for s in ('NYUv2', 'DDAD'):
        idx, real, lines, units = units_for(s, tree)
        meas = L.measured_eta(idx, lines, L.PAPER_B[s], L.ETA_GROUPS[s])
        runs = []
        for seed in [7] + list(range(8, 8+K)):
            r = L.control(idx, real, s, units, meas['targets'], L.SEVEN.index(s), seed=seed)
            runs.append(dict(seed=seed, shares=r['calibration']['shares'], mean_eta2=r['calibration']['mean_eta2'],
                             cov={k: v['coverage'] for k, v in r['coverage'].items()}, n_eff=r['n_eff']['N_eff']))
            if seed == 7:
                print(s, 'seed 7 (registered):', json.dumps({k: round(100*v, 2) for k, v in runs[-1]['cov'].items()}), 'N_eff %.2f' % runs[-1]['n_eff'],
                      'shares', json.dumps(r['calibration']['shares']), flush=True)
        summ = {}
        for k in units:
            c = 100*np.array([x['cov'][k] for x in runs[1:]])
            summ[k] = dict(seed7=100*runs[0]['cov'][k], other_seeds_mean=float(c.mean()), sd=float(c.std(ddof=1)), lo=float(c.min()), hi=float(c.max()), K=len(c))
        ne = np.array([x['n_eff'] for x in runs[1:]])
        summ['N_eff'] = dict(seed7=runs[0]['n_eff'], other_seeds_mean=float(ne.mean()), sd=float(ne.std(ddof=1)))
        for k, v in summ.items():
            print(' ', s, k, json.dumps({a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()}), flush=True)
        out[s] = dict(measured=meas['targets'], summary=summ, runs=runs)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pu1_control_seeds_out.json'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
