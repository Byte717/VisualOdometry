"""L03: same_photos.py line 43 counts true-camera runs by the suffix _withK. Two runs that got the true camera have no suffix
(x4_constant.HAD_CAMERA; K42 RESULT.md; e28 LK lines; paper 3.2 'four more models that we have only with the true camera'). HAMMER sign with them."""
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def main(argc, *argv):
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz'); runs = list(z['runs'].astype(str)); ds, pl, E = z['ds'].astype(str), z['pl'].astype(str), z['E']; k = ds == 'HAMMER'
    h = {r: float(np.nanmean([np.nanmean(E[k, j][pl[k] == u]) for u in np.unique(pl[k])])) for j, r in enumerate(runs) if r.endswith('_withK') or r in ('metric3d_v2', 'metricanything_depthmap')}
    a = {r: v for r, v in h.items() if r.endswith('_withK')}
    for name, d in (('suffix _withK only (as same_photos.py)', a), ('all runs with the true camera', h)):
        print(f'{name}: {len(d)} runs, too far {sum(v > 0 for v in d.values())}, smallest {min(d.values()):+.3f} ({min(d, key=d.get)}), middle {np.median(list(d.values())):+.3f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
