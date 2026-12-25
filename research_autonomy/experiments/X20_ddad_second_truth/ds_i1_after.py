"""After DS-I1's result: what differs between the two calibration files? (cannot change the word)

python ds_i1_after.py      on ilab3, next to ds_i1.py
"""
import sys

import numpy as np

import ds_i1 as I
import run as R


def main(argc: int, *argv: str) -> int:
    for a, b in I.PAIRS:
        A, B = I.scene(a), I.scene(b)
        both = sorted(k for k in A if k in B)
        cams = sorted({k[0] for k in both})
        one = {n: [k for k in both if k[0] == n][0] for n in cams}
        m = {n: I.vector(np.linalg.inv(A[one[n]]['mount']) @ B[one[n]]['mount']) for n in cams}
        print(a, b, '\n  camera mounts, second file against first: largest turn', max(np.degrees(np.linalg.norm(v[:3])) for v in m.values()).round(5), 'degrees, largest shift', max(np.linalg.norm(v[3:]) for v in m.values()).round(5), 'm')
        L = [x['mount'] @ x['files'] for x in (A[one['CAMERA_01']], B[one['CAMERA_01']])]      # laser's mount on the car
        v = I.vector(np.linalg.inv(L[0]) @ L[1])
        print('  laser mount, second against first: turn', np.degrees(v[:3]).round(4), 'shift', v[3:].round(4), 'm, together', np.linalg.norm(v[3:]).round(4))
        t = lambda f: int(f[:16]) / 1e6
        k = [x for x in both if x[0] == 'CAMERA_01']
        late = [(t(B[x]['laser']) - t(A[x]['laser'])) for x in k]
        p = sorted((t(f), A[n, f]['pose'][:3, 3]) for n, f in A if n == 'CAMERA_01')
        v = [np.linalg.norm(p[i + 1][1] - p[i][1]) / (p[i + 1][0] - p[i][0]) for i in range(len(p) - 1)]
        print('  laser files, second minus first: median', round(1000 * float(np.median(late)), 2), 'ms, range', round(1000 * min(late), 2), round(1000 * max(late), 2), '| speed of the car', round(float(np.median(v)), 2), 'm/s | speed x time', round(float(np.median(v) * abs(np.median(late))), 4), 'm')
    d = [R.filed(f'{I.TRUTH}/{i}')[1] for i in I.TWICE]
    s = (d[0] > 0) & (d[1] > 0)
    e = np.log(d[1][s] / d[0][s])
    print('double photo: points', [int((x > 0).sum()) for x in d], 'same pixel', int(s.sum()), '| ln second / first: median', np.median(e), 'share within .001, .01', (abs(e) < .001).mean().round(4), (abs(e) < .01).mean().round(4), '| median of all points', [float(np.median(x[x > 0]).round(4)) for x in d])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
