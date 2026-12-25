"""Diagnosis of L99.5, L585.4, L585.5 (Table S5 'What is left, %' on iBims-1 and DDAD).
Runs the source's own view() from code/x16/cutouts.py on the stored normalized intrinsics (meta.json of the MoGe benchmark,
raw copy fetched by the replicator into recompute/G09_s8_cuts__a/ilab/moge_eval_meta.tsv), and measures, with the source's
own cut (w, h), what share of the stored photo the cut really keeps, by a dense grid of stored pixels pushed through the
loader's turn (independent of the replicator's polygon code). Also the share in the turned plane and in solid angle.
usage: python check_shares.py     (read-only; writes check_shares.json next to itself)"""
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f'{HERE}/../../../..')
spec = importlib.util.spec_from_file_location('cutouts', f'{ROOT}/code/x16/cutouts.py'); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
TSV = f'{ROOT}/audits/A1_replication/recompute/G09_s8_cuts__a/ilab/moge_eval_meta.tsv'
N = 1500  # grid points per side of the stored photo


def rot(K):
    """the loader's turn, as in cutouts.view()"""
    Ki = np.linalg.inv(K); d = Ki @ [.5, .5, 1]; d /= np.linalg.norm(d); v = np.cross(d, [0, 0, 1]); c = d[2]
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return Ki, np.eye(3)+S+S @ S/(1+c)


def shares(K, aspect):
    off, w, h, kept = C.view(K, aspect); Ki, R = rot(K)
    u = (np.arange(N)+.5)/N; U, V = np.meshgrid(u, u); P = np.stack([U.ravel(), V.ravel(), np.ones(U.size)], 1) @ Ki.T @ R.T
    x, y = P[:, 0]/P[:, 2], P[:, 1]/P[:, 2]; inside = (np.abs(x) <= w/2) & (np.abs(y) <= h/2)
    pixels = inside.mean()                                     # share of the stored photo's pixels (= its own-plane area) inside the cut
    jac = 1/np.linalg.norm(np.stack([U.ravel(), V.ravel(), np.ones(U.size)], 1) @ Ki.T, axis=1)**3
    solid = (jac*inside).sum()/jac.sum()                       # solid-angle share (dOmega ~ dA_own / |ray|^3 on the plane z=1)
    q = np.c_[[[0, 0], [0, 1], [1, 1], [1, 0]], np.ones(4)] @ Ki.T @ R.T; q = q[:, :2]/q[:, 2:]
    quad = .5*abs(np.dot(q[:, 0], np.roll(q[:, 1], -1))-np.dot(q[:, 1], np.roll(q[:, 0], -1)))
    H, V = 1/K[0, 0], 1/K[1, 1]
    return dict(turn=off, source_kept=kept, pixels=pixels, solid=solid, turned_plane=w*h/quad, quad_over_own=quad/(H*V), cos3=np.cos(np.radians(off))**3)


def main(argc: int, *argv: str) -> int:
    Ks = defaultdict(list)
    for line in open(TSV):
        path, js = line.rstrip('\n').split('\t'); s = path.split('/')[1]
        if s == 'ETH3D' and any(x in path for x in C.LOCKED): continue
        Ks[s].append(tuple(np.round(np.array(json.loads(js)['intrinsics'], float).ravel(), 9)))
    out = {}
    print('set: photos, cameras; medians over photos of: turn deg | source kept (cut area in turned plane / stored area in own plane) | pixel share | turned-plane share | solid-angle share | quad/own | cos^3(turn)')
    for s, (w, h) in C.SIZE.items():
        cnt = Counter(Ks[s]); per = {k: shares(np.array(k).reshape(3, 3), w/h) for k in cnt}
        med = {f: float(np.median(np.repeat([per[k][f] for k in cnt], [cnt[k] for k in cnt]))) for f in next(iter(per.values()))}
        out[s] = dict(photos=sum(cnt.values()), cameras=len(cnt), **med)
        print(f'{s}: {sum(cnt.values())}, {len(cnt)}; {med["turn"]:.2f} | {100*med["source_kept"]:.2f} | {100*med["pixels"]:.2f} | {100*med["turned_plane"]:.2f} | {100*med["solid"]:.2f} | {med["quad_over_own"]:.4f} | {med["cos3"]:.4f}')
    json.dump(out, open(f'{HERE}/check_shares.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
