"""X17, looked at AFTER the result was known: description only, no rule was fixed for any of this. By distance, how much is added with the camera, the constant by distance, single photos, the strip on its own pixels.
The strip against the whole photo, the assumed lens and the day of the photos were added after two readers of the paper had asked for them.
usage: python code/x17/after.py <folder with NN.npz> <records.jsonl>"""
import collections
import glob
import json
import sys
import numpy as np
CONST = .0407; BINS = ((0, 8), (8, 12), (12, 18), (18, 30), (30, 1e9)); F = dict(A='W', W='W', T='T', C='C', L='L', S='S')


def main(argc: int, *argv: str) -> int:
    files = sorted(glob.glob(f'{argv[1]}/*.npz')); assert len(files) == 40; ln = lambda a, b: np.log(a.astype(np.float64)/b); P = []; dr = []
    for f in files:
        z = np.load(f); H, W = z['shape_W']; at = z['at_W']; y, x = at//W, at % W; x0 = (W-2*H)//2; win = (x >= x0) & (x < x0+2*H); p = {}
        assert np.array_equal(z['truth_W'][win], z['truth_C']); hs = z['shape_S'][0]; yc = z['at_C']//(2*H); ys = z['at_S']//z['shape_S'][1]; off = [o for o in range(H-hs+1) if (m := (yc >= o) & (yc < o+hs)).sum() == len(ys) and np.array_equal(z['truth_C'][m], z['truth_S'])]; assert len(off) == 1; mid = (yc >= off[0]) & (yc < off[0]+hs)
        t = z['truth_C']; p['near'] = np.mean(t < 12); p['t'] = np.median(t); p['strip share'] = hs/H
        for c in 'UK':
            e = {k: ln(z[f'{k}_{c}'], z[f'truth_{F[k[0]]}']) for k in ('W18', 'W36', 'T18', 'T36', 'C18', 'C36', 'L18', 'L36')}; w = ln(z[f'W36_{c}'][win], t); k = ln(z[f'C36_{c}'], t); s = ln(z[f'S36_{c}'], z['truth_S'])
            p[c, 'four'] = np.mean([np.median(e[b])-np.median(e[a]) for a, b in (('W18', 'C18'), ('W36', 'C36'), ('T18', 'L18'), ('T36', 'L36'))])
            p[c, 'strip'] = [np.median(w[mid]), np.median(k[mid]), np.median(s)]
            for i, (a, b) in enumerate(BINS):
                g = (t >= a) & (t < b); p[c, 'n', i] = g.sum(); p[c, 'shift', i] = np.median(k[g])-np.median(w[g]); p[c, 'helps', i] = abs(np.median(k[g])+CONST) < abs(np.median(k[g])); p[c, 'C36', i] = np.median(k[g])
            for n, v in (('W36', e['W36']), ('C36', e['C36'])): p[c, n] = [abs(np.median(v)), abs(np.median(v)+CONST)]
        for n in ('W36', 'C36', 'L36', 'S36'): d = z[f'{n}_K'].astype(np.float64)-z[f'{n}_U']; p['add', n] = [np.median(d), np.ptp(d)]
        P.append(p); dr.append(str(z['id']).split('/')[0])
    u = sorted(set(dr)); A = np.array([[d == k for d in dr] for k in u], float); A /= A.sum(1, keepdims=True); B = np.random.default_rng(20261225).integers(0, len(u), (10000, len(u)))
    def m(k, j=None): v = A @ np.array([p[k] if j is None else p[k][j] for p in P], float); q = v[B].mean(1); return f'{v.mean():+.3f} [{np.quantile(q, .025):+.3f}, {np.quantile(q, .975):+.3f}]'
    print('Looked at after the result was known; description only. 40 photos,', len(u), 'drives; drives equal, 10,000 redraws')
    print('share of measured points of the cut photo nearer than 12 m, mean', f"{np.mean([p['near'] for p in P]):.2f}", '; median true depth, middle photo', f"{np.median([p['t'] for p in P]):.1f} m; height of the strip {np.mean([p['strip share'] for p in P]):.2f} of the photo")
    for c, n, s in (('U', 'camera unknown', -1), ('K', 'true camera', 1)):
        v = np.array([p[c, 'four'] for p in P]); print(f'\n{n}: photos whose error moves the stated way (mean of the four comparisons) {int((s*v > 0).sum())} of 40')
        for i, (a, b) in enumerate(BINS): print(f'  true distance {a} to {b if b < 1e9 else "..."} m: fewest points {min(p[c, "n", i] for p in P)}; W36 to C36, same pixels {m((c, "shift", i))}; error on C36 {m((c, "C36", i))}; the constant helps on C36 in {sum(p[c, "helps", i] for p in P)} of 40 photos')
        print(f'  mean size of the error: W36 {m((c, "W36"), 0)}, plus the constant {m((c, "W36"), 1)}; C36 {m((c, "C36"), 0)}, plus the constant {m((c, "C36"), 1)}')
        print(f'  middle rows only (pixels of the strip), signed error: W36 {m((c, "strip"), 0)}; C36 {m((c, "strip"), 1)}; S36 {m((c, "strip"), 2)}')
    print('\nmetres that the camera adds to the map, the same at every point of a photo (largest spread inside a photo', f"{max(p['add', n][1] for p in P for n in ('W36', 'C36', 'L36', 'S36')):.5f} m): "+'; '.join(f'{n} {m(("add", n), 0)}' for n in ('W36', 'C36', 'L36', 'S36')))
    for c, n in (('U', 'camera unknown'), ('K', 'true camera')):
        for p in P: a = p[c, 'strip']; p[c, 'sd'] = a[2]-a[0], a[1]-a[0]
        print(f'on the pixels of the strip, against the whole photo, {n}: strip {m((c, "sd"), 0)}; cut photo {m((c, "sd"), 1)}')
    R = [x for x in map(json.loads, open(argv[2])) if x['cam'] == 'U']
    for k, n in (('W36', 'whole photo'), ('C36', 'cut photo')): v = np.array([(x['fov'], x['fov_true']) for x in R if x['setting'] == k]); assert len(v) == 40; print(f'lens without the camera, {n}, degrees, middle photo: assumed {np.median(v[:, 0]):.1f}, true {np.median(v[:, 1]):.1f}; assumed too wide on {int((v[:, 0] > v[:, 1]).sum())} of 40')
    print('photos per day:', dict(collections.Counter(d[:10] for d in dr)))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
