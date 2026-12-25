"""V3_within_0005: independent check of the C1 medians |e(frame L) - e(published)| on the cut photos.
Reads raw data only (results/x22/*.jsonl, records.jsonl.gz, results/dimed_errors/errors_44runs.npz); imports nothing from the repo."""
import glob, gzip, json, sys
import numpy as np


def main(argc: int, *argv: str) -> int:
    root = argv[1]
    z = np.load(f'{root}/results/dimed_errors/errors_44runs.npz')
    E, runs, ds, fn = z['E'], [str(r) for r in z['runs']], z['ds'].astype(str), z['fn'].astype(str)
    col = {r: j for j, r in enumerate(runs)}
    pub = {(s, f): j for j, (s, f) in enumerate(zip(ds.tolist(), fn.tolist()))}
    five = ['moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']
    key = {'U': '', 'K': '_withK'}
    for src in ('raw', 'gz'):
        R = {}
        it = (json.loads(l) for p in sorted(glob.glob(f'{root}/results/x22/*.jsonl')) for l in open(p)) if src == 'raw' else (json.loads(l) for l in gzip.open(f'{root}/results/x22/records.jsonl.gz', 'rt'))
        for r in it:
            if r['frame'] == 'L': R[(r['model'], r['set'], r['id'], r['cam'])] = r
        print(f'\n== source {src}: {len(R)} frame-L records')
        sets = sorted({k[1] for k in R}); print('sets with L rows:', sets)
        # the photo list as the spec defines it: every 20th photo of each of the six run sets, in the order of the published file
        six = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']
        tick = {(s, i) for s in six for i in fn[ds == s].tolist()[::20]}
        Lphotos = {(k[1], k[2]) for k in R}
        print('tick photos', len(tick), '| L photos', len(Lphotos), '| L not in tick', len(Lphotos - tick), '| tick not in L', len(tick - Lphotos))
        out = {}
        for m in five:
            for c in 'UK':
                d_all, d_cov, n_short = [], [], 0
                for (s, i) in sorted(tick):
                    r = R.get((m, s, i, c))
                    if r is None or r['e'] is None: continue
                    d = abs(r['e'] - E[pub[s, i], col[m + key[c]]])
                    d_all.append(d)
                    if r['n'] >= .99 * r['n_truth']: d_cov.append(d)
                    else: n_short += 1
                a, b = np.array(d_all), np.array(d_cov)
                out[m, c] = float(np.median(b))
                print(f'{m:25s} {c}: n={len(b):3d} (short cover {n_short}) median {np.median(b):.8f}  median(no cover rule) {np.median(a):.8f}  mean {b.mean():.6f}  p90 {np.quantile(b, .9):.5f}  <=.0005: {np.median(b) <= .0005}  4dp {np.median(b):.4f}')
        mx = max(out.values()); print('largest median', f'{mx:.8f}', 'at', max(out, key=out.get), '| models with U or K median > .0005:', sorted({m for (m, c), v in out.items() if v > .0005}))
        # whole photos against published on the same tick photos (the paper's ".018 to .040")
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
