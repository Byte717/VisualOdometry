"""X22: one model on the whole photos of six benchmarks, without (U) and with (K) the true camera. Rules: experiments/X22_table5_uncut/SPEC.md. Runs on the cluster, one GPU.
Frames: W the whole stored photo; L the loader's cut photo, on every 20th photo of a set (control C1); R the whole photo made smaller to the pixel count of the cut one, KITTI and the Uni models only (description).
Camera X: a focal length 1.10 times too long, on W where L is run (control C3). e: all measured points; e_in: only those inside the part that the loader keeps.
Stage 1: all of KITTI and every 20th photo of the other sets. Stage 2: the rest, only after judge.py --controls holds.
usage: python run.py <model> --smoke                     a made-up picture; opens no photo
       python run.py --dry <list.json>                    no model: truth and frames of every 20th photo
       python run.py <model> <list.json> <out dir> <stage>     one line per photo and way in <model>_<stage>.jsonl; picks up where it stopped
Truth is used for scoring only."""
import hashlib
import inspect
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

VO = os.environ['VO']; sys.path[:0] = [f'{VO}/code/ra', f'{VO}/code/x16']
import cutouts
import models

LOCKED = ('delivery_area', 'pipes', 'terrace'); NAMES = ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2', 'moge2_normal')
SIZE = dict(NYUv2=(640, 480), KITTI=(750, 375), ETH3D=(2048, 1365), DDAD=(1400, 700), HAMMER=(1664, 832)) | {'iBims-1': (640, 480)}
SHA = dict(moge2='3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5', moge2_normal='280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01', metricanything_pointmap='f3b49bf78bc2699e79a7c8a53498d4520b30d2c1620c5c4f6f02cc7e94229d58', foundationgeo='029f04f3afeafc223886ae92d136f0257d8e341ec31883351123890947301ea5', unidepth_v2='ba73d3de735302ccc64a50f1e557122050c4b1893e6060b28dba05d6af3e67c6', unik3d='890be79699dd68abb3c9a3aab24b528bf09d97eca4dd073e3e83c0a2028566b2')
HOME = dict(moge2='moge_pinned/moge', moge2_normal='moge_pinned/moge', metricanything_pointmap='metric-anything', foundationgeo='FoundationGeo', unidepth_v2='UniDepth', unik3d='UniK3D')          # folder of the code that must run
FILE = dict(moge2=('microsoft/moge-2-vitl', '*.pt'), moge2_normal=('microsoft/moge-2-vitl-normal', '*.pt'), metricanything_pointmap=('yjh001/metricanything_student_pointmap', '*.pt'), foundationgeo=('mxliu-hku/FoundationGeo-1.1', '*.pt'), unidepth_v2=('lpiccinelli/unidepth-v2-vitl14', 'model.safetensors'), unik3d=('lpiccinelli/unik3d-vitl', 'model.safetensors'))


class Model:
    """The model as code/models.py runs it. For the MoGe-like ones the network runs once per picture and its output is used for every camera, because the camera enters only afterwards."""
    def __init__(self, name):
        with open(models.snap(*FILE[name]), 'rb') as f: assert hashlib.file_digest(f, 'sha256').hexdigest() == SHA[name], 'another weights file'
        self.g = models.load(name); at = inspect.getfile(type(self.g.m)); assert f'/{HOME[name]}/' in at, ('code of another model', name, at); print(name, 'runs', at.split('/vo/')[-1], flush=True); self.kept = None; self.once = isinstance(self.g, models.MoGeLike)
        self.kw = dict(num_tokens=int(self.g.m.num_tokens_range[1])) if self.once else {}      # level 9 of the published runs, the same on every frame
        if self.once: self.net = self.g.m.forward; self.g.m.forward = self.cached; print(name, self.kw, flush=True)

    def cached(self, *a, **k):
        if self.kept is None: self.kept = self.net(*a, **k)
        return {i: v.clone() if torch.is_tensor(v) else v for i, v in self.kept.items()}

    def __call__(self, rgb, cams, where):
        self.kept = None; out = {}
        for c, K in cams.items():
            try: out[c] = self.g.predict(rgb, K, where=f'{where} {c}', **self.kw)
            except models.depth_guard.BadDepth as x: print('LOST', x, flush=True); out[c] = dict(depth=np.full(rgb.shape[:2], np.nan, np.float32), fov_x=None)
        return out


def longer(K): K = K.copy(); K[0, 0] *= 1.1; K[1, 1] *= 1.1; return K


def inside(K, hw, aspect):
    """Pixels of the whole photo that lie in the part kept by the loader (its own geometry, code/x16/cutouts.py). K in pixels."""
    H, W = hw; k = K.copy(); k[0] /= W; k[1] /= H; _, w, h, _ = cutouts.view(k, aspect); Ki = np.linalg.inv(k); d = Ki @ [.5, .5, 1]; d /= np.linalg.norm(d); v = np.cross(d, [0, 0, 1])
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3)+S+S @ S/(1+d[2]); y, x = np.mgrid[:H, :W]; q = np.stack([(x+.5)/W, (y+.5)/H, np.ones((H, W))], -1) @ (R @ Ki).T
    return (np.abs(q[..., 0]/q[..., 2]) <= w/2) & (np.abs(q[..., 1]/q[..., 2]) <= h/2)


def small(rgb, K, n):
    """The photo with about n pixels, same shape; K follows."""
    H, W = rgb.shape[:2]; a = (n/(H*W))**.5; h, w = round(H*a), round(W*a); t = F.interpolate(torch.from_numpy(rgb).permute(2, 0, 1)[None].float(), (h, w), mode='bilinear', align_corners=False, antialias=True); k = K.copy(); k[0] *= w/W; k[1] *= h/H
    return t[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy(), k


def score(d, g, part=None):
    if d.shape != g.shape: d = F.interpolate(torch.from_numpy(np.nan_to_num(d))[None, None].float(), g.shape, mode='bilinear', align_corners=False)[0, 0].numpy()
    m = (g > 0) & np.isfinite(d) & (d > 0); n = int(m.sum()); o = dict(e=None, n=n, n_truth=int((g > 0).sum()))
    if not n: return o
    r = np.log(d[m].astype(np.float64)/g[m]); o |= dict(e=float(np.median(r)), q=[round(float(x), 5) for x in np.quantile(r, (.1, .25, .75, .9))])
    if part is not None: k = part[m]; o |= dict(e_in=float(np.median(r[k])) if k.any() else None, n_in=int(k.sum()))
    return o


def smoke(name):
    rng = np.random.default_rng(0); y, x = np.mgrid[:375, :1242]; rgb = np.stack([x/1242*200, y/375*200, (x+y) % 60*3], -1); rgb = (rgb+rng.normal(0, 8, rgb.shape)).clip(0, 255).astype(np.uint8)
    K = np.array([[721.5, 0, 609.6], [0, 721.5, 172.9], [0, 0, 1]]); m = Model(name); cams = dict(U=None, K=K, X=longer(K))
    for _ in range(3): torch.cuda.synchronize(); a = time.time(); o = m(rgb, cams, 'made-up'); torch.cuda.synchronize(); print(f'{name}: U, K and X {time.time()-a:.2f} s; middle depth', {c: round(float(np.nanmedian(v['depth'])), 4) for c, v in o.items()}, 'angle', {c: round(v['fov_x'], 1) for c, v in o.items()})
    if m.once: m.g.m.forward = m.net
    print('against plain calls, largest relative difference', {c: float(np.nanmax(np.abs(m.g.predict(rgb, k, where='made-up')['depth']/o[c]['depth']-1))) for c, k in cams.items()})
    g = np.where(rng.random(rgb.shape[:2]) < .05, np.nan_to_num(o['K']['depth'])*np.exp(-.1), 0); print('planted error +.1:', score(o['K']['depth'], g)); print(f'memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB'); return 0


class Photos:
    """Reads the listed photos and nothing else. list.json: {set: [[file, place], ...]}"""
    def __init__(self, path):
        import prep_mogeeval as pm
        for k in [k for k in sys.modules if k.split('.')[0] == 'moge']: del sys.modules[k]      # MetricAnything brings its own package of this name; the loader keeps the pinned one
        self.list = json.load(open(path)); assert set(self.list) <= set(SIZE) and not any(x in i for x in LOCKED for i, _ in self.list.get('ETH3D', [])), 'a set or scene that is not allowed'
        self.L = {s: pm.EvalDataLoaderPipeline(f'{VO}/data/moge_eval/{s}', *SIZE[s]) for s in self.list}; self.memo = {}
        for s, v in self.list.items(): self.L[s].filenames = [i for i, _ in v]          # the loader's own list is replaced by ours

    def read(self, job):
        s, k = job; i, place = self.list[s][k]; q = self.L[s]._load_instance(k); assert q['filename'] == i and q['image'].dtype == np.uint8; rgb = q['image'].copy(); H, W = rgb.shape[:2]; K = q['intrinsics'].astype(np.float64).copy(); K[0] *= W; K[1] *= H
        d = np.where(q['depth_mask'] & np.isfinite(q['depth']), q['depth'], 0).astype(np.float32); key = (s, H, W, *K.ravel().round(3)); part = self.memo.get(key); cut = None
        if part is None: part = self.memo[key] = inside(K, (H, W), SIZE[s][0]/SIZE[s][1])
        if k % 20 == 0:
            p = self.L[s]._process_instance({a: (b.copy() if hasattr(b, 'copy') else b) for a, b in q.items()}); assert p.get('label_type') != 'invalid', (s, i); w, h = SIZE[s]; k2 = p['intrinsics'].numpy().astype(np.float64).copy(); k2[0] *= w; k2[1] *= h
            cut = (p['image'].permute(1, 2, 0).numpy()*255).round().clip(0, 255).astype(np.uint8), np.where(p['depth_mask'].numpy(), p['depth'].numpy(), 0).astype(np.float32), k2
        return s, i, place, rgb, d, K, part, cut


def dry(path):
    P = Photos(path)
    for s, v in P.list.items():
        with ThreadPoolExecutor(4) as ex: rows = list(ex.map(P.read, [(s, k) for k in range(0, len(v), 20)]))
        gap = [abs(np.log(np.median(d[(d > 0) & p])/np.median(c[1][c[1] > 0]))) for _, _, _, _, d, _, p, c in rows]; pos = [d[d > 0] for _, _, _, _, d, *_ in rows]
        print(f'{s}: {len(rows)} photos, sizes {sorted({r[3].shape[:2] for r in rows})[:4]}, cut {sorted({r[7][0].shape[:2] for r in rows})}; measured points {min(map(len, pos))} to {max(map(len, pos))}, depth {min(x.min() for x in pos):.2f} to {max(x.max() for x in pos):.1f} m; share of pixels kept {np.median([r[6].mean() for r in rows]):.3f}; middle depth of the kept part against the loader\'s truth, middle |ln| {np.median(gap):.4f}, largest {max(gap):.4f}', flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    name = argv[1]
    if name == '--dry': return dry(argv[2])
    assert name in NAMES
    if argv[2] == '--smoke': return smoke(name)
    P = Photos(argv[2]); out, stage = argv[3], argv[4]; assert stage in '12'; os.makedirs(out, exist_ok=True); path = f'{out}/{name}_{stage}.jsonl'; first = lambda s, k: s == 'KITTI' or k % 20 == 0
    if os.path.exists(path):           # a line cut off by a stop is dropped; a photo counts as done only with all its lines, which are written at once
        good = [x for x in open(path).read().split('\n')[:-1]]; open(path, 'w').write(''.join(x+'\n' for x in good)); done = {(r['set'], r['id']) for r in map(json.loads, good) if r['last']}; keep = [x for x in good if (lambda r: (r['set'], r['id']) in done)(json.loads(x))]; open(path, 'w').write(''.join(x+'\n' for x in keep))
    else: done = set()
    jobs = [(s, k) for s, v in P.list.items() for k in range(len(v)) if first(s, k) == (stage == '1') and (s, v[k][0]) not in done]
    if name == 'moge2_normal': only = {tuple(x) for x in json.load(open(f'{VO}/code/x22/x17_photos.json'))}; jobs = [(s, k) for s, k in jobs if (s, P.list[s][k][0]) in only]; assert stage == '1' and len(jobs)+len(done) == 40
    m = Model(name); t0 = time.time(); torch.set_num_threads(4)
    with ThreadPoolExecutor(4) as ex, open(path, 'a') as f:
        for a in range(0, len(jobs), 12):
            for s, i, place, rgb, d, K, part, cut in ex.map(P.read, jobs[a:a+12]):
                ways = [('W', rgb, d, K, part)]; rows = []
                if cut is not None: ways.append(('L', *cut, None))
                if s == 'KITTI' and not m.once: ways.append(('R', *(lambda x: (x[0], d, x[1]))(small(rgb, K, SIZE[s][0]*SIZE[s][1])), part))
                for frame, p, g, k, inn in ways:
                    cams = dict(U=None, K=k) | (dict(X=longer(k)) if frame == 'W' and cut is not None else {})
                    rows += [dict(set=s, id=i, place=place, model=name, frame=frame, cam=c, fed=list(p.shape[:2]), tokens=m.kw.get('num_tokens'), fov=o['fov_x'], fov_true=models.fov_from_K(k, p.shape[1]), last=False, **score(o['depth'], g, inn)) for c, o in m(p, cams, f'{s} {i} {frame}').items()]
                rows[-1]['last'] = True; f.write(''.join(json.dumps(r)+'\n' for r in rows)); f.flush()
            if a % 120 == 0: print(f'{name} stage {stage}: {min(a+12, len(jobs))} of {len(jobs)} photos, {time.time()-t0:.0f} s', flush=True)
    print('DONE', name, stage, len(jobs), 'photos', round(time.time()-t0), 's', flush=True); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
