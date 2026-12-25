"""DS-I1: two calibrations of the same moment (rules: DS_I1_RULES.md). Runs on the cluster, next to motion.py and run.py.

python ds_i1.py OUT.json
"""
import json
import os
import sys

import numpy as np

import run as R

D = os.path.expandvars('/freespace/local/$USER/x20/ddad')
T = D + '/set/ddad_train_val'
TRUTH = os.path.expandvars('/common/users/$USER/vo/data/moge_eval/DDAD')
PAIRS = [('000151', '000172'), ('000152', '000168'), ('000165', '000185'), ('000170', '000180')]
TWICE = ('val/000148/CAMERA_05', 'val/001879/CAMERA_05')


def matrix(p):
    q, t = p['rotation'], p['translation']
    w, x, y, z = np.array([q['qw'], q['qx'], q['qy'], q['qz']]) / np.linalg.norm([q['qw'], q['qx'], q['qy'], q['qz']])
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = t['x'], t['y'], t['z']
    return M


def vector(A):
    """Turn vector (radians) and shift (metres) of a rigid change."""
    a = np.arccos(np.clip((np.trace(A[:3, :3]) - 1) / 2, -1, 1))
    v = np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]]) / 2
    return np.r_[v * (a / np.sin(a) if a > 1e-9 else 1), A[:3, 3]]


def rigid(v):
    a, M = np.linalg.norm(v[:3]), np.eye(4)
    if a > 0:
        x, y, z = v[:3] / a
        C = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        M[:3, :3] = np.eye(3) + np.sin(a) * C + (1 - np.cos(a)) * C @ C
    M[:3, 3] = v[3:]
    return M


def scene(name):
    f = [x for x in os.listdir(f'{T}/{name}') if x.startswith('scene_')][0]
    s = json.load(open(f'{T}/{name}/{f}'))
    key = {d['key']: d for d in s['data']}
    cal = {k: json.load(open(f'{T}/{name}/calibration/{k}.json')) for k in {m['calibration_key'] for m in s['samples']}}
    out = {}
    for m in s['samples']:
        d = {key[k]['id']['name']: key[k]['datum'] for k in m['datum_keys']}
        c = cal[m['calibration_key']]
        L, l = d['LIDAR']['point_cloud'], c['names'].index('LIDAR')
        for n in d:
            if n.startswith('CAMERA'):
                i, j = d[n]['image'], c['names'].index(n)
                k = c['intrinsics'][j]
                out[n, os.path.basename(i['filename'])] = dict(laser=os.path.basename(L['filename']), K=np.array([[k['fx'], k['skew'], k['cx']], [0, k['fy'], k['cy']], [0, 0, 1]]), pose=matrix(i['pose']), mount=matrix(c['extrinsics'][j]), files=np.linalg.inv(matrix(c['extrinsics'][j])) @ matrix(c['extrinsics'][l]))
    return out


def move(points, Ka, A, Kb):
    """Pixels and depths (u, v, z) in the uncut photo, moved by A and drawn with Kb."""
    X = np.linalg.inv(Ka) @ np.c_[points[:, :2], np.ones(len(points))].T * points[:, 2]
    X = A[:3, :3] @ X + A[:3, 3:]
    p = Kb @ X
    return np.c_[(p[:2] / p[2]).T, X[2]]


def filed(i, K):
    """Laser points of a filed photo as (u, v, z) in the uncut photo, its depth map, rows cut at the top."""
    _, d, Kf = R.filed(f'{TRUTH}/{i}')
    top = int(round(K[1, 2] - Kf[1, 2]))
    v, u = np.nonzero(d)
    return np.c_[u, v + top, d[v, u]].astype(float), d, top


def main(argc: int, *argv: str) -> int:
    where = dict(l.strip().split(',') for l in open(D + '/map.csv') if l.startswith('val/'))
    out = dict(pairs={}, controls={})
    for how in ('files',):
        for a, b in PAIRS:
            A, B = scene(a), scene(b)
            both = [k for k in A if k in B]
            C = {}
            for n in sorted({k[0] for k in both}):
                x = [k for k in both if k[0] == n]
                C[n] = dict(D=np.median([vector(B[k][how] @ np.linalg.inv(A[k][how])) for k in x], 0), spread=np.std([vector(B[k][how] @ np.linalg.inv(A[k][how])) for k in x], 0), Ka=A[x[0]]['K'], Kb=B[x[0]]['K'], moments=len(x))
            photos = []
            for S in (A, B):
                x = [(S['CAMERA_01', f], S[n, f]) for m, f in S if m == 'CAMERA_01' for n in ('CAMERA_05', 'CAMERA_06', 'CAMERA_09')]
                turn = [np.degrees(np.linalg.norm(vector(np.linalg.inv(np.linalg.inv(u['pose']) @ w['pose']) @ np.linalg.inv(u['mount']) @ w['mount'])[:3])) for u, w in x]
                print('  poses against calibration file, camera to camera, degrees: median', np.median(turn).round(4), 'largest', np.max(turn).round(4))
            for i, s in where.items():
                if s not in (a, b):
                    continue
                n = i.split('/')[2]
                c = C[n]
                Ka, Kb, M, sign = (c['Ka'], c['Kb'], rigid(c['D']), 1) if s == a else (c['Kb'], c['Ka'], np.linalg.inv(rigid(c['D'])), -1)
                p, d, top = filed(i, Ka)
                p = p[np.random.default_rng(R.number('DS-I1 ' + i) % 2 ** 32).permutation(len(p))[:1500]]
                q = move(p, Ka, M, Kb)
                e = np.log(q[:, 2]) - np.log(R.laser_at(d, np.c_[np.round(q[:, 0]), q[:, 1] - top], 0))
                tilt = move(p, Ka, rigid(np.r_[np.radians(.15), 0, 0, 0, 0, 0]) @ M, Kb)
                photos.append(dict(id=i, scene=s, value=float(sign * np.nanmedian(e)) if np.isfinite(e).sum() >= 50 else None, points=int(np.isfinite(e).sum()), columns=float(sign * np.median(q[:, 0] - p[:, 0])), rows=float(sign * np.median(q[:, 1] - p[:, 1])), size=float(np.median(np.hypot(*(q - p)[:, :2].T))), largest=float(np.abs(q - p)[:, :2].max()), largest_ln=float(np.abs(np.log(q[:, 2] / p[:, 2])).max()), planted=float(abs(np.median(tilt[:, 1] - q[:, 1])) / (Kb[1, 1] * np.tan(np.radians(.15))))))
                if how + i in (how + TWICE[0],):
                    p, _, _ = filed(i, Ka)
                    _, d2, top2 = filed(TWICE[1], Kb)
                    share = {}
                    for name, w in (('moved', move(p, Ka, M, Kb)), ('not moved', p)):
                        u, v = np.round(w[:, 0]).astype(int), np.round(w[:, 1] - top2).astype(int)
                        inside = (u >= 1) & (v >= 1) & (u < d2.shape[1] - 1) & (v < d2.shape[0] - 1)
                        near = np.array([d2[y - 1:y + 2, x - 1:x + 2].ravel() for x, y in zip(u[inside], v[inside])])
                        with np.errstate(divide='ignore'):
                            share[name] = float((np.abs(np.log(near) - np.log(w[inside, 2])[:, None]).min(1) <= .01).mean())
                    out['controls'][how] = dict(share, points=len(p))
            v = [x['value'] for x in photos if x['value'] is not None]
            out['pairs'][f'{how} {a}+{b}'] = dict(value=float(np.median(v)), photos=len(v), lowest=min(v), highest=max(v), shift=float(np.median([x['size'] for x in photos])), largest=max(x['largest'] for x in photos), largest_ln=max(x['largest_ln'] for x in photos), planted=[min(x['planted'] for x in photos), max(x['planted'] for x in photos)],
                cameras={n: dict(moments=c['moments'], turn_degrees=np.degrees(c['D'][:3]).round(4).tolist(), shift_metres=c['D'][3:].round(4).tolist(), spread_degrees=float(np.degrees(c['spread'][:3]).max()), focal_ln=float(np.log(c['Kb'][0, 0] / c['Ka'][0, 0])), centre=(c['Kb'][:2, 2] - c['Ka'][:2, 2]).round(2).tolist(), rows=float(np.median([x['rows'] for x in photos if x['id'].endswith(n)] or [np.nan])), columns=float(np.median([x['columns'] for x in photos if x['id'].endswith(n)] or [np.nan])), value=float(np.median([x['value'] for x in photos if x['id'].endswith(n) and x['value'] is not None] or [np.nan]))) for n, c in C.items()}, each=photos)
        v = np.array([out['pairs'][f'{how} {a}+{b}']['value'] for a, b in PAIRS])
        s = float((np.mean(v ** 2) / 2) ** .5)
        o = [out['pairs'][f'{how} {a}+{b}'] for a, b in PAIRS]
        good = out['controls'][how]['moved'] >= .8 and all(.95 <= x <= 1.05 for p in o for x in p['planted'])
        word = 'not measured' if not good else 'the two calibrations are equal: nothing learned' if all(p['largest'] < .05 and p['largest_ln'] < .0005 for p in o) else 'what changes in the calibration between scenes gives at most half' if 2.37 * s <= .0239 else 'calibration alone can reach all' if s >= .0338 else 'calibration alone can reach half' if s >= .0239 else 'open'
        out[how] = dict(s=s, lower=.649 * s, upper=2.37 * s, word=word)
        print(how, out[how], '\n  control', out['controls'][how])
        for k, p in out['pairs'].items():
            if k.startswith(how):
                print(' ', k, {x: p[x] if isinstance(p[x], int) else np.round(p[x], 4).tolist() for x in ('value', 'photos', 'lowest', 'highest', 'shift', 'largest', 'largest_ln', 'planted')})
                for n, c in p['cameras'].items():
                    print('    ', n, {x: np.round(y, 4).tolist() for x, y in c.items()})
    json.dump(out, open(argv[1], 'w'), indent=0)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
