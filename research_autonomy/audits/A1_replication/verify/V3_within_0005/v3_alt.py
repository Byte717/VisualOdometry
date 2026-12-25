"""V3_within_0005: alternative readings of 'within .0005 (middle photo)': pooled over both cameras per model, pooled over all."""
import glob, json
import numpy as np


def main(argc: int, *argv: str) -> int:
    root = argv[1]
    z = np.load(f'{root}/results/dimed_errors/errors_44runs.npz')
    E, runs, ds, fn = z['E'], [str(r) for r in z['runs']], z['ds'].astype(str), z['fn'].astype(str)
    col = {r: j for j, r in enumerate(runs)}; pub = {(s, f): j for j, (s, f) in enumerate(zip(ds.tolist(), fn.tolist()))}
    key = {'U': '', 'K': '_withK'}; five = ['moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']
    D = {}
    for p in sorted(glob.glob(f'{root}/results/x22/*.jsonl')):
        for l in open(p):
            r = json.loads(l)
            if r['frame'] == 'L' and r['model'] in five: D.setdefault((r['model'], r['cam']), []).append(abs(r['e'] - E[pub[r['set'], r['id']], col[r['model'] + key[r['cam']]]]))
    allv = []
    for m in five:
        v = D[m, 'U'] + D[m, 'K']; allv += v
        print(f'{m:25s} pooled U+K n={len(v)} median {np.median(v):.8f}')
    print(f'all five, both cameras n={len(allv)} median {np.median(allv):.8f}')
    for m in five:
        for c in 'UK':
            v = np.array(D[m, c]); print(f'{m:25s} {c} share of photos with |d| <= .0005: {np.mean(v <= .0005):.3f}; <= .0006: {np.mean(v <= .0006):.3f}; median {np.median(v):.6f}; sorted 89th,90th of 179: {np.sort(v)[88]:.8f}, {np.sort(v)[89]:.8f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
