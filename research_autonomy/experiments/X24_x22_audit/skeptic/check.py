"""Skeptic's checks of X24 RESULT.md (after the result; no GPU, no model). Reads X24 records, X22 records, the DIMED npz.
usage: python skeptic/check.py   (from the X24 folder)"""
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X24 = os.path.dirname(HERE)
RA = os.path.dirname(os.path.dirname(X24))
MODELS = ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2')


def load_mine():
    out = {}
    for mo in MODELS:
        for line in open(os.path.join(X24, 'records', f'x24_{mo}.jsonl')):
            r = json.loads(line)
            if 'run' in r:
                continue
            out[(r['set'], r['id'], r['frame'], r['model'], r['cam'])] = r
    return out


def load_x22(keys):
    out = {}
    with gzip.open(os.path.join(RA, 'results', 'x22', 'records.jsonl.gz'), 'rt') as f:
        for line in f:
            r = json.loads(line)
            k = (r['set'], r['id'], r.get('frame'), r['model'], r['cam'])
            if k in keys:
                out[k] = r
    return out


def main(argc: int, *argv: str) -> int:
    J = json.load(open(os.path.join(X24, 'sample.json')))
    mine = load_mine()
    x22 = load_x22(set(mine))
    print(f'maps mine {len(mine)}, matched in X22 {len(x22)}')

    def d(s, mo, c, fr='W', ids=None):
        ks = [k for k in mine if k[0] == s and k[2] == fr and k[3] == mo and k[4] == c and (ids is None or k[1] in ids)]
        return np.array([mine[k]['e'] - x22[k]['e'] for k in ks]), ks

    print('\n1. Exact values behind the two CLOSE cells')
    v, _ = d('KITTI', 'unik3d', 'K'); print(f'  KITTI unik3d K: n {len(v)} median |d| {np.median(np.abs(v)):.6f} mean d {v.mean():+.6f} share |d|>.002 {np.mean(np.abs(v) > .002):.3f} share d<0 {np.mean(v < 0):.3f} largest |d| {np.abs(v).max():.5f}')
    v, _ = d('KITTI', 'unik3d', 'U'); print(f'  KITTI unik3d U: n {len(v)} median |d| {np.median(np.abs(v)):.6f} mean d {v.mean():+.6f} share d<0 {np.mean(v < 0):.3f}')
    for mo in ('unidepth_v2',):
        for c in 'UK':
            v, _ = d('KITTI', mo, c); print(f'  KITTI {mo} {c}: median |d| {np.median(np.abs(v)):.6f} mean d {v.mean():+.6f} share d<0 {np.mean(v < 0):.3f}')
    # K minus U per photo (paired): isolates what only the camera path adds
    for mo in ('unik3d', 'unidepth_v2', 'moge2'):
        for s in ('KITTI', 'HAMMER', 'DDAD', 'NYUv2', 'ETH3D', 'iBims-1'):
            vk, kk = d(s, mo, 'K'); vu, ku = d(s, mo, 'U')
            assert [k[1] for k in kk] == [k[1] for k in ku]
            p = vk - vu
            print(f'  paired dK - dU {mo:12s} {s:8s} n {len(p):2d} mean {p.mean():+.5f} median {np.median(p):+.5f} share<0 {np.mean(p < 0):.2f}')

    print('\n2. Camera effect e_K - e_U, mine minus X22, unrounded')
    for g, sets in (('HAMMER', ('HAMMER',)), ('KITTI', ('KITTI',)), ('OTHER', ('NYUv2', 'ETH3D', 'iBims-1', 'DDAD'))):
        for mo in MODELS:
            a = []; b = []
            for s in sets:
                for k in [k for k in mine if k[0] == s and k[2] == 'W' and k[3] == mo and k[4] == 'K']:
                    ku = k[:4] + ('U',)
                    a.append(mine[k]['e'] - mine[ku]['e']); b.append(x22[k]['e'] - x22[ku]['e'])
            print(f'  {g:6s} {mo:24s} mine {np.mean(a):+.5f} X22 {np.mean(b):+.5f} diff {np.mean(a) - np.mean(b):+.5f}')

    print('\n3. Frame L (40 gate photos): X24 also gives K with cx = u w - .5 there (prep.py l. 144); X22 does not (run.py l. 100)')
    for mo in MODELS:
        for c in 'UK':
            row = []
            for s in ('KITTI', 'HAMMER', 'NYUv2', 'ETH3D', 'iBims-1', 'DDAD'):
                v, _ = d(s, mo, c, 'L'); row.append(f'{s} {v.mean():+.5f}({len(v)})')
            v = np.concatenate([d(s, mo, c, 'L')[0] for s in ('KITTI', 'HAMMER', 'NYUv2', 'ETH3D', 'iBims-1', 'DDAD')])
            print(f'  {mo:24s} {c}: all mean {v.mean():+.5f} median |d| {np.median(np.abs(v)):.5f}; ' + '  '.join(row))
    # paired K-U on L for the Uni models, per set
    for mo in ('unik3d', 'unidepth_v2', 'moge2'):
        for s in ('KITTI', 'HAMMER', 'DDAD', 'iBims-1', 'NYUv2', 'ETH3D'):
            vk, kk = d(s, mo, 'K', 'L'); vu, ku = d(s, mo, 'U', 'L'); p = vk - vu
            print(f'  L paired dK - dU {mo:12s} {s:8s} n {len(p):2d} mean {p.mean():+.5f} share<0 {np.mean(p < 0):.2f}')
    # focal length in pixels on W and L, KITTI (from fov_true)
    for fr in ('W', 'L'):
        ks = [k for k in mine if k[0] == 'KITTI' and k[2] == fr and k[3] == 'unik3d' and k[4] == 'K']
        f = [mine[k]['fed'][1]/(2*np.tan(np.radians(mine[k]['fov_true'])/2)) for k in ks]
        print(f'  KITTI {fr}: fed {sorted({tuple(mine[k]["fed"]) for k in ks})[:3]}, focal px median {np.median(f):.1f}; half a pixel = {np.degrees(.5/np.median(f)):.4f} deg')
    for s in ('HAMMER', 'NYUv2', 'ETH3D', 'iBims-1', 'DDAD'):
        ks = [k for k in mine if k[0] == s and k[2] == 'W' and k[3] == 'unik3d' and k[4] == 'K']
        f = [mine[k]['fed'][1]/(2*np.tan(np.radians(mine[k]['fov_true'])/2)) for k in ks]
        print(f'  {s} W: fed {sorted({tuple(mine[k]["fed"]) for k in ks})[:2]}, focal px median {np.median(f):.1f}; half a pixel = {np.degrees(.5/np.median(f)):.4f} deg')

    print('\n4. G1-style: X24-L and X22-L against the DIMED published errors on the same 40 gate photos (Uni models, K)')
    z = np.load(os.path.join(RA, 'results', 'dimed_errors', 'errors_44runs.npz'), allow_pickle=True)
    E, runs, ds, fn = z['E'], [str(x) for x in z['runs']], np.asarray(z['ds']).astype(str), np.asarray(z['fn']).astype(str)
    row = {(a, b): i for i, (a, b) in enumerate(zip(ds, fn))}
    for mo in ('unik3d', 'unidepth_v2', 'moge2'):
        for c in 'UK':
            col = runs.index(mo if c == 'U' else mo + '_withK')
            out = []
            for s in ('KITTI', 'HAMMER', 'DDAD', 'iBims-1', 'NYUv2', 'ETH3D', None):
                gs = [p for p in J['gate'] if s is None or p['set'] == s]
                a = np.array([mine[(p['set'], p['id'], 'L', mo, c)]['e'] - E[row[(p['set'], p['id'])], col] for p in gs])
                b = np.array([x22[(p['set'], p['id'], 'L', mo, c)]['e'] - E[row[(p['set'], p['id'])], col] for p in gs])
                out.append(f'{s or "all40"} X24 {np.median(np.abs(a)):.5f}/{a.mean():+.5f} X22 {np.median(np.abs(b)):.5f}/{b.mean():+.5f}')
            print(f'  {mo:12s} {c} (median |diff| / mean diff): ' + ' | '.join(out))

    print('\n5. Sample mean |e|, KITTI, true camera')
    for mo in ('unik3d', 'unidepth_v2'):
        ks = [k for k in mine if k[0] == 'KITTI' and k[2] == 'W' and k[3] == mo and k[4] == 'K']
        a = np.mean([abs(mine[k]['e']) for k in ks]); b = np.mean([abs(x22[k]['e']) for k in ks])
        print(f'  {mo}: mine {a:.5f} X22 {b:.5f} diff {a - b:+.5f} ({100*(a - b)/b:+.2f}% of X22)')

    print('\n6. The HAMMER photo scene5_traj1_naked_1/000240: X22 quantiles of ln(pred/truth) (10, 25, 75, 90%) and e')
    i = 'scene5_traj1_naked_1/000240'
    for mo in MODELS:
        for c in 'UK':
            k = ('HAMMER', i, 'W', mo, c)
            print(f'  {mo:24s} {c}: X22 e {x22[k]["e"]:+.5f} q {x22[k].get("q")}  mine e {mine[k]["e"]:+.5f}  n {mine[k]["n"]} = {x22[k]["n"]}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
