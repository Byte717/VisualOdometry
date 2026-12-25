"""D12 blind recompute, step 2: parity checks and counts (no bootstrap).

P658.2/.7  number of cut photos run for depthpro2_h (frame L), cam K and U
P658.3     median over those photos of |e_L,K - e_pub(depthpro2_h_withK)|
P658.4     largest per-set median of the same
P658.5     iBims-1 median of |e_L,U - e_pub(depthpro2_h)|
P658.8     all photos, cam U
Counts: 18 = published runs other than MoGe-2 with both an unknown-camera and a true-camera run;
        13 = those of the 18 not run on whole photos (frame W in x22/x36).
Also: which DIODE camera of x25 ('K' or 'J') reproduces the published withK errors (top token level).
"""
import os
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETS6 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']


def main(argc: int, *argv: str) -> int:
    d = np.load(HERE + '/data.npz', allow_pickle=False)
    keys = list(d.keys())
    res = {}
    for cam, run in (('K', 'depthpro2_h_withK'), ('U', 'depthpro2_h')):
        allv, per = [], {}
        for s in SETS6:
            eL = d[f'E_L|depthpro2_h|{cam}_{s}']
            ep = d[f'E_pub|{run}_{s}']
            m = ~np.isnan(eL)
            diff = np.abs(eL[m] - ep[m])
            per[s] = (int(m.sum()), float(np.median(diff)), float(diff.max()))
            allv.append(diff)
        allv = np.concatenate(allv)
        res[cam] = {'n': int(len(allv)), 'median_all': float(np.median(allv)), 'max_all': float(allv.max()), 'per_set': per,
                    'max_set_median': max(v[1] for v in per.values())}
    print(json.dumps(res, indent=1))
    # five x22 models: same parity, for comparison
    for m in ('moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2'):
        for cam in ('U', 'K'):
            run = m + ('' if cam == 'U' else '_withK')
            v = np.concatenate([np.abs(d[f'E_L|{m}|{cam}_{s}'] - d[f'E_pub|{run}_{s}'])[~np.isnan(d[f'E_L|{m}|{cam}_{s}'])] for s in SETS6])
            print('parity', m, cam, len(v), round(float(np.median(v)), 5))
    # counts
    runs = sorted({k[6:].rsplit('_', 1)[0] for k in keys if k.startswith('E_pub|')})
    base = sorted({r[:-6] for r in runs if r.endswith('_withK')} & set(runs))
    eighteen = [r for r in base if r != 'moge2']
    whole_models = sorted({k.split('|')[1] for k in keys if k.startswith('E_W|')})
    rerun = [r for r in eighteen if r in whole_models]
    print('runs with U and K, other than moge2:', len(eighteen), eighteen)
    print('of these run on whole photos:', rerun, '-> not run again:', len(eighteen) - len(rerun))
    print('L-frame photos depthpro2_h:', res['K']['n'], res['U']['n'])
    # DIODE camera of x25
    for lev in ('top', 'mid'):
        for m in ('moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2'):
            for cam in ('U', 'K', 'J'):
                k = f'E_{lev}W|{m}|{cam}_DIODE'
                if k not in d:
                    continue
                e = d[k]
                mm = ~np.isnan(e)
                run = m + ('' if cam == 'U' else '_withK')
                print('DIODE', lev, m, cam, int(mm.sum()), round(float(np.median(np.abs(e[mm] - d[f'E_pub|{run}_DIODE'][mm]))), 5))
    # x25 top level on cut photos vs published (sanity of the x25 L frame)
    for m in ('moge2', 'unik3d', 'foundationgeo'):
        for cam in ('U', 'K'):
            run = m + ('' if cam == 'U' else '_withK')
            v = []
            for s in SETS6:
                e = d[f'E_topL|{m}|{cam}_{s}']
                mm = ~np.isnan(e)
                v.append(np.abs(e[mm] - d[f'E_pub|{run}_{s}'][mm]))
            v = np.concatenate(v)
            print('x25 top L vs pub', m, cam, len(v), round(float(np.median(v)), 5))
    with open(HERE + '/checks.json', 'w') as f:
        json.dump({'parity_dp2h': res, 'n18': len(eighteen), 'eighteen': eighteen, 'rerun': rerun,
                   'n13': len(eighteen) - len(rerun)}, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
