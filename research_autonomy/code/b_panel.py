"""Block B panel. Step `pick` lists the images; then predict.py runs the four members with --maps; step `pack` writes the blind panel and, apart from it, the truth.
usage: python b_panel.py pick <data root> <out dir>   |   python b_panel.py pack <out dir> <member results dir>
       python b_panel.py refs <out dir>   (reference photos for source B2)
Blind panel item: rgb, logz (mean of the members' log depth, no intrinsics), f (geometric mean focal in rgb pixels). No truth, no true focal."""
import collections
import hashlib
import json
import os
import re
import sys

import cv2
import numpy as np

import depth_guard

ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
FAM = {'iBims-1': ('mb/iBims-1', 100, 1), 'ZEDD': ('g1/zedd', 46, 1), 'NYUv2': ('mb/NYUv2', 110, 1), 'DDAD': ('mb/DDAD', 50, 2), 'KITTI': ('mb/KITTI', 28, 2), 'DIODE': ('mb/DIODE', 20, 3), 'RELLIS-3D': ('g1/rellis', 20, 3), 'ETH3D': ('mb/ETH3D', 10, 4), 'FIORD': ('g1/fiord', 4, 10), 'HAMMER': ('mb/HAMMER', 7, 6)}


def site(f, r):
    """Physical site, on the cautious side: neighbouring NYUv2 and DDAD frames are pooled because their scene names are not in the files."""
    i = r['id']
    if f == 'NYUv2':
        return f'block{int(i)//8:03d}'
    if f == 'DDAD':
        return f"block{int(i.split('/')[1])//80:02d}"
    if f == 'HAMMER':
        return re.match(r'scene\d+', i).group(0)
    if f == 'DIODE':
        return '/'.join(i.split('/')[1:4])
    return r['scene']


def even(v, n):
    return [v[i] for i in sorted(set(np.linspace(0, len(v)-1, min(n, len(v))).round().astype(int)))]


def main(argc, *argv):
    if argv[1] == 'pick':
        root, out = argv[2:4]; os.makedirs(f'{out}/full', exist_ok=True); L = []
        for f, (p, ns, per) in FAM.items():
            by = collections.defaultdict(list); [by[site(f, r)].append(r) for r in map(json.loads, open(f'{root}/{p}/index.jsonl'))]; S = even(sorted(by), ns); order = sorted(S, key=lambda s: hashlib.sha256(f'r4b:{f}:{s}'.encode()).hexdigest()); half = {s: ('dev', 'judge')[i % 2] for i, s in enumerate(order)}
            for s in S:
                L += [dict(id=f"{f}/{r['id']}", family=f, scene=s, half=half[s], npz=os.path.relpath(f"{root}/{p}/{r['npz']}", f'{out}/full')) for r in even(by[s], per)]
        n1 = collections.Counter()
        for r in sorted((r for r in L if r['half'] == 'dev'), key=lambda r: hashlib.sha256(('stage1:'+r['id']).encode()).hexdigest()):
            r['stage1'] = n1[r['family']] < 10; n1[r['family']] += r['stage1']
        open(f'{out}/full/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in L)
        for f in FAM:
            q = [r for r in L if r['family'] == f]; print(f, len(q), 'images', {h: (sum(r['half'] == h for r in q), len({r['scene'] for r in q if r['half'] == h})) for h in ('dev', 'judge')}, 'stage1', sum(r.get('stage1', False) for r in q))
        print('total', len(L), 'judge sites', len({(r['family'], r['scene']) for r in L if r['half'] == 'judge'})); return 0
    if argv[1] == 'refs':            # 24 dev photos outside Stage 1, log-spaced in true central distance, at most 4 per family, one per site
        out = argv[2]; B = {r['id']: r for r in map(json.loads, open(f'{out}/blind/index.jsonl'))}; C = [(t['ln_centre'], B[t['id']]) for t in map(json.loads, open(f'{out}/truth/truth.jsonl')) if t['ln_centre'] is not None and B[t['id']]['half'] == 'dev' and not B[t['id']]['stage1']]; pick, nf, used = [], collections.Counter(), set()
        for x in np.linspace(np.log(.6), np.log(60), 24):
            q = min((c for c in C if nf[c[1]['family']] < 4 and (c[1]['family'], c[1]['scene']) not in used), key=lambda c: (abs(c[0]-x), c[1]['id'])); pick.append(q); nf[q[1]['family']] += 1; used.add((q[1]['family'], q[1]['scene']))
        open(f'{out}/refs.jsonl', 'w').writelines(json.dumps(dict(id=r['id'], family=r['family'], npz=r['npz'], distance=float(np.exp(c))))+'\n' for c, r in pick); print('refs', dict(nf), [round(float(np.exp(c)), 2) for c, _ in pick]); return 0
    out, res = argv[2:4]; R = [json.loads(x) for x in open(f'{out}/full/index.jsonl')]; P = {m: {r['id']: r for r in map(json.loads, open(f'{res}/{m}.jsonl')) if r['reg'] == 'U'} for m in ENS}; os.makedirs(f'{out}/blind', exist_ok=True); os.makedirs(f'{out}/truth', exist_ok=True); bi, tr = [], []
    for r in R:
        z = np.load(f"{out}/full/{r['npz']}"); rgb, g = z['rgb'], z['depth']; h, w = rgb.shape[:2]; fn = r['id'].replace('/', '__'); M = [depth_guard.require_saved(np.load(f'{res}/maps/{m}_U/{fn}.npy').astype(np.float32), (h, w), m, r['id']) for m in ENS]; k = 384/max(h, w); hs, ws = round(h*k), round(w*k)
        with np.errstate(divide='ignore', invalid='ignore'):
            lz = np.mean([np.log(cv2.resize(d, (ws, hs), interpolation=cv2.INTER_NEAREST)) for d in M], 0)
        fx = float(np.exp(np.mean([np.log(w/2/np.tan(np.radians(P[m][r['id']]['fov'])/2)) for m in ENS]))); np.savez_compressed(f'{out}/blind/{fn}.npz', rgb=rgb, logz=lz.astype(np.float16), f=fx); bi.append(dict(id=r['id'], family=r['family'], scene=r['scene'], half=r['half'], stage1=r.get('stage1', False), npz=fn+'.npz', hw=[h, w]))
        gg = cv2.resize(g, (ws, hs), interpolation=cv2.INTER_NEAREST) if g.shape != (hs, ws) else g; v = (gg > 0) & np.isfinite(gg) & np.isfinite(lz); c = np.zeros_like(v); c[hs//3:hs-hs//3, ws//3:ws-ws//3] = True; e = lambda q: float(np.median(lz[q]-np.log(gg[q]))) if q.sum() >= 30 else None
        tr.append(dict(id=r['id'], e_ens=e(v), n=int(v.sum()), e_centre=e(v & c), ln_centre=float(np.median(np.log(gg[v & c]))) if (v & c).sum() >= 30 else None, ln_f=float(np.log(fx/z['K'][0, 0])), e_members={m: P[m][r['id']]['e_med'] for m in ENS}))
    open(f'{out}/blind/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in bi); open(f'{out}/truth/truth.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in tr); a = np.array([t['e_ens']-np.mean(list(t['e_members'].values())) for t in tr]); print('packed', len(bi), 'no centre truth', sum(t['e_centre'] is None for t in tr), 'median-of-mean minus mean-of-medians: median |.| %.4f max %.3f' % (np.median(abs(a)), abs(a).max()))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
