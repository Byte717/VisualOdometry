"""Combine member depth maps into the registered arms and score each image. CPU only.

usage: python arms.py focals <panel> <results>            -> <results>/consensus_focal.json, unik3d_focal.json (per image, no truth used)
       python arms.py gate1 <panel> <results>             -> <results>/arms.jsonl
       python arms.py gate2 <panel> <results> <sfm dir>   -> <results>/labels.jsonl
Depth maps come from predict.py --maps. ensemble = geometric mean of the four frozen members at each pixel."""
import collections
import json
import math
import sys

import cv2
import numpy as np

import depth_guard
from predict import score

ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']


def rd(p):
    return [json.loads(x) for x in open(p)]


def logmap(res, m, reg, i):
    d = np.load(f"{res}/maps/{m}_{reg}/{i.replace('/', '__')}.npy").astype(np.float32); d[~(d > 0)] = np.nan
    return np.log(d)


def up(l, hw):
    return cv2.resize(depth_guard.require_saved(np.exp(l), hw, 'saved map or average'), hw[::-1], interpolation=cv2.INTER_NEAREST)


def mean(ls):
    return np.mean(np.stack(ls), 0)


def shiftof(a, b):
    return float(np.nanmedian(a-b))


def focals(panel, res):
    f = collections.defaultdict(dict)
    for m in ENS:
        for r in rd(f'{res}/{m}.jsonl'):
            if r['reg'] == 'U':
                f[r['id']][m] = r['fov']
    c, u = {}, {}
    for r in rd(f'{panel}/index.jsonl'):
        w = np.load(f"{panel}/{r['npz']}")['rgb'].shape[1]; g = lambda fov: w/(2*math.tan(math.radians(fov)/2)); v = f[r['id']]
        c[r['id']] = float(np.exp(np.mean([np.log(g(v[m])) for m in ENS]))); u[r['id']] = g(v['unik3d'])
    json.dump(c, open(f'{res}/consensus_focal.json', 'w')); json.dump(u, open(f'{res}/unik3d_focal.json', 'w'))


def gate1(panel, res):
    with open(f'{res}/arms.jsonl', 'w') as out:
        for r in rd(f'{panel}/index.jsonl'):
            i = r['id']; g = np.load(f"{panel}/{r['npz']}")['depth']; a = {}
            for reg in 'UK':
                L = {m: logmap(res, m, reg, i) for m in ENS+['moge2']}; e = mean([L[m] for m in ENS]); ma = L['metricanything_pointmap']
                a.update({f'{m}/{reg}': v for m, v in L.items()}); a[f'ensemble/{reg}'] = e; a[f'MA x ensemble scalar/{reg}'] = ma+shiftof(e, ma)
            S = [logmap(f'{res}/consensus', m, 'S', i) for m in ENS]; a['consensus focal + size/U'] = S[0]+shiftof(mean(S), S[0])
            a['MA with UniK3D focal/U'] = logmap(f'{res}/unik3dfocal', 'metricanything_pointmap', 'S', i)
            for n, l in a.items():
                out.write(json.dumps(dict(id=i, family=r['family'], scene=r['scene'], arm=n, **(score(up(l, g.shape), g) or dict(fail=True))))+'\n')


def gate2(panel, res, sfm):
    info = {x['scene']: x for x in json.load(open(f'{sfm}/info.json'))}; foc = json.load(open(f'{sfm}/focal.json')); by = collections.defaultdict(list)
    for r in rd(f'{panel}/index.jsonl'):
        by[r['scene']].append(r)
    with open(f'{res}/labels.jsonl', 'w') as out:
        for s, rows in by.items():
            z = np.load(f'{sfm}/{s}.npz') if foc.get(s) else {}; E = {}
            for r in rows:
                q = np.load(f"{panel}/{r['npz']}"); regs = ['U', 'K']+(['S'] if foc.get(s) else [])
                E[r['id']] = dict(gt=q['depth'], K=q['K'], w=q['rgb'].shape[1], hw=q['rgb'].shape[:2], L={g: mean([logmap(res, m, g, r['id']) for m in ENS]) for g in regs}, r={})
                k = r['npz'][:-4]
                if k in z:
                    p = z[k]; h, w = q['rgb'].shape[:2]
                    for g, l in E[r['id']]['L'].items():
                        y = np.clip((p[:, 1]*l.shape[0]/h).astype(int), 0, l.shape[0]-1); x = np.clip((p[:, 0]*l.shape[1]/w).astype(int), 0, l.shape[1]-1); v = l[y, x]-np.log(p[:, 2]); v = v[np.isfinite(v)]
                        if len(v) >= 30:
                            E[r['id']]['r'][g] = float(np.median(v))
            med = {g: np.median([e['r'][g] for e in E.values() if g in e['r']]) for g in 'UKS' if sum(g in e['r'] for e in E.values()) >= 5}
            for r in rows:
                e = E[r['id']]; l1 = e['L']['U']; lab = {'L1': (l1, True)}
                for n, g in (('L2', 'U'), ('L3', 'S'), ('L4', 'K')):
                    ok = g in med and g in e['r']; lab[n] = (e['L'][g]+med[g]-e['r'][g], True) if ok else (l1, False)
                lab['K ensemble'] = (e['L']['K'], True); lab['S ensemble'] = (e['L']['S'], True) if 'S' in e['L'] else (l1, False)
                for n, (l, c) in lab.items():
                    out.write(json.dumps(dict(id=r['id'], family=r['family'], scene=s, arm=n, covered=c, f_sfm=foc.get(s), f_gt=float(e['K'][0, 0]), f0=info[s].get('f0'), **(score(up(l, e['gt'].shape), e['gt']) or dict(fail=True))))+'\n')


def main(argc, *argv):
    {'focals': focals, 'gate1': gate1, 'gate2': gate2}[argv[1]](*argv[2:])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
