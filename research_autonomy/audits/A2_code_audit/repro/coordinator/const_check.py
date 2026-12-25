"""Coordinator's independent recomputation of the constant's gain (Table 5, row 1) from errors_44runs.npz, own code.
Counting: photos equal in a place, places equal in a set, sets equal. Places as in code/paper_numbers.py place()."""
import re
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def place(s, f):
    p = f.split('/')
    if s in ('KITTI', 'ETH3D'): return p[0]
    if s == 'DIODE': return '/'.join(p[1:4])
    if s == 'HAMMER': return re.match(r'scene\d+', p[0])[0]
    if s == 'NYUv2': return int(re.findall(r'\d+', f)[-1]) // 8
    if s == 'DDAD': return int(p[1]) // 80
    return f


def main(argc: int, *argv: str) -> int:
    z = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz'); E, runs, ds, fn = z['E'], list(z['runs']), z['ds'], z['fn']
    for arm, run in (('U', 'moge2'), ('K', 'moge2_withK')):
        e = E[:, runs.index(run)]; ok = np.isfinite(e)
        out = {}
        for c in (0, .0407):
            per = []
            for s in sorted(set(ds)):
                m = (ds == s) & ok; P = {}
                for f, v in zip(fn[m], e[m]): P.setdefault(place(s, f), []).append(abs(v + c))
                per.append((s, len(P), np.mean([np.mean(x) for x in P.values()])))
            out[c] = per
        a, b = np.mean([x[2] for x in out[0]]), np.mean([x[2] for x in out[.0407]])
        print(arm, run, 'places', {s: n for s, n, _ in out[0]}, f'mean|e| {a:.4f} -> {b:.4f}, gain {100*(1-b/a):.2f}%')
        print('   per set gain', {s: round(100*(1-y[2]/x[2]), 1) for x, y in zip(out[0], out[.0407]) for s in [x[0]]})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
