"""Does the error that two lines share hang on how photos are cut and fed? Same 191 photos and the same two ways as same_photos.py; stored errors only, after the fact (D144). UniK3D is not in our older runs, so the Uni line is UniDepthV2-L alone here; the MoGe line is MoGe-2 and MetricAnything.
Correlation (Pearson) of the two lines' mean errors over the places of a set, set mean removed. It is not the c_place of the paper, which has other weights and a third part per photo. Places redrawn 10,000 times.
usage: python code/x16/shared_error.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, f'{HERE}/../x12']
import e28_without_diode as D
import same_photos as S


def main(argc: int, *argv: str) -> int:
    os.chdir(S.ROOT); E, ds, pl, _, _ = D.read_public(); fn = np.load('results/dimed_errors/errors_44runs.npz')['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(S.MAN))['domains']; src = {f'{d}_{e["index"]:03d}': (S.SET[d], e['source']) for d in man for e in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{S.E020}{m}.jsonl'))} for m in S.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at]; s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]
    e = lambda m, w: np.array([E[S.PAIR[m]][at[k]] if w == 1 else rec[m][k]['full_U']['log_scale'] for k in keys]); rng = np.random.default_rng(20261224)
    print('camera unknown; place part, MoGe line against UniDepthV2-L; (1) cut-outs, published | (2) whole photos, our older runs | (2) minus (1)')
    for q in S.S4:
        u = np.unique(p[s == q]); T = {}
        for w in (1, 2): a, b = (e('moge2_vitl', w)+e('metricanything', w))/2, e('unidepthv2', w); T[w] = np.array([[x[(s == q) & (p == v)].mean() for v in u] for x in (a, b)])
        I = np.vstack([np.arange(len(u)), rng.integers(0, len(u), (10000, len(u)))])
        def r(T): X = T[:, I]; X = X-X.mean(2, keepdims=True); return (X[0]*X[1]).sum(1)/np.sqrt((X[0]**2).sum(1)*(X[1]**2).sum(1)+1e-30)
        g = {w: r(T[w]) for w in (1, 2)}; g[3] = g[2]-g[1]; f = lambda x: f'{x[0]:+.2f} [{np.percentile(x[1:], 2.5):+.2f}, {np.percentile(x[1:], 97.5):+.2f}]'
        print(f'   {q}, {len(u)} places: {f(g[1])} | {f(g[2])} | {f(g[3])}; the same line in both ways: MoGe line {np.corrcoef(T[1][0], T[2][0])[0, 1]:+.2f}, UniDepthV2-L {np.corrcoef(T[1][1], T[2][1])[0, 1]:+.2f}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
