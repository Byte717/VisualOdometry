"""L02_weighting_4 (bound only, not a reproduction): on the seven benchmarks and on TUM-Ref, 'the average' is scored as the mean of the members' per-photo e.
Table 1 scores the error of the averaged ln-depth map instead (code/arms.py:58-60). There are no maps for DIMED, and the TUM-Ref records (code/x16/tumref_two_ways.py) are not on this Mac and have no 'ensemble' arm.
So the printed values cannot be recomputed with a map average. This script bounds the size of the difference on the 338 Gate 1 photos, where both exist (experiments/R2/gate1_records).
Counting as in Table 1: photos equal within a place (scene), places equal within a set, sets equal. Read-only. usage: python L02_weighting_4.py"""
import gzip
import json
import os

import numpy as np

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']


def main(argc: int, *argv: str) -> int:
    for arm in 'UK':
        A = {}
        for s, f in (('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')):
            d = {}
            for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')):
                m, a = r['arm'].rsplit('/', 1)
                if a == arm and (m in ENS or m == 'ensemble') and r['e_med'] is not None: d.setdefault(r['id'], {})[m] = r['e_med']; d[r['id']]['scene'] = r['scene']
            ids = sorted(i for i in d if all(m in d[i] for m in ENS+['ensemble']))
            mp = np.array([d[i]['ensemble'] for i in ids]); me = np.array([np.mean([d[i][m] for m in ENS]) for i in ids]); ma = np.array([d[i]['metricanything_pointmap'] for i in ids]); sc = np.array([d[i]['scene'] for i in ids])
            pm = lambda x: np.mean([np.abs(x[sc == u]).mean() for u in np.unique(sc)])
            A[s] = (pm(mp), pm(me), pm(ma))
            print(f'{arm} {s}: {len(ids)} photos; |e(map average) - mean of members e|: middle {np.median(np.abs(mp-me)):.4f}, largest {np.abs(mp-me).max():.4f}; mean|e| map {A[s][0]:.4f}, mean of e {A[s][1]:.4f}, MetricAnything {A[s][2]:.4f}')
        m = np.mean(list(A.values()), 0)
        print(f'{arm}: gain of the average of four over MetricAnything, sets equal: map {100*(1-m[0]/m[2]):.2f}% (as scored in Table 1), mean of members e {100*(1-m[1]/m[2]):.2f}%; difference {100*(m[0]-m[1])/m[2]:+.2f} points\n')
    print('Reading: the two definitions differ by about .01 points without the camera and .6 points with it, on these photos. Printed benchmark/TUM-Ref gains at .1 precision could move by a few tenths; deciding needs per-pixel maps (a GPU rerun).')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
