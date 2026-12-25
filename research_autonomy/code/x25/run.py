"""X25: Table 5 with fewer image tokens. Rules: experiments/X25_tokens/SPEC.md. Runs on the cluster, one GPU. Built on the frozen runner of X22 (code/x22/run.py), which is imported, not copied: same models, weights, code folders, photo list, loader, truth and score.
Levels: tokens of the MoGe-like models; resolution level of the Uni models. low = 1,200 tokens / level 0; mid = 1,800 / level 3; top = the most each allows / level 9, as in X22.
Frames: W the whole stored photo; L the loader's cut photo. DIODE: W only, because the loader changes nothing there. Cameras: U none, K the one of the benchmark, as in the published runs (DIODE: 1,321 pixels in width and height, stored as 1.29041 and 1.72101 of the photo). Extra on DIODE, description: J, the lens that its photos show, 1,336 by 1,321 (X15).
The photos of the control come first in every half, so that it can be read before the rest is run. low: all photos. mid: every <step>-th photo. top: every 20th photo, only as a control against X22 and the published errors.
usage: python run.py <model> --time                                       made-up pictures of the sizes of the sets; opens no photo
       python run.py <model> <list.json> <out dir> <step of mid, 0 = none> [share, shares]        one line per photo, level, frame and camera in <model>_<share>.jsonl; picks up where it stopped
Truth is used for scoring only."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

VO = os.environ['VO']; sys.path.insert(0, f'{VO}/code/x22')
import importlib.util
_s = importlib.util.spec_from_file_location('x22_run', f'{VO}/code/x22/run.py'); X = importlib.util.module_from_spec(_s); _s.loader.exec_module(X)
X.SIZE['DIODE'] = (1024, 768); LEVELS = dict(low=(1200, 0), mid=(1800, 3), top=(None, 9)); NAMES = X.NAMES[:5]


class Model(X.Model):
    def __init__(self, name):
        super().__init__(name); self.top = dict(self.kw); lo, hi = self.g.m.num_tokens_range if self.once else (0, 0); assert not self.once or (lo <= 1200 and hi >= 1800), (lo, hi)
        if not self.once: c = self.g.m.shape_constraints; assert (c['pixels_min'], c['pixels_max']) == (200000, 600000), c; print(name, c, flush=True)

    def at(self, level):
        t, r = LEVELS[level]
        if self.once: self.kw = dict(num_tokens=t) if t else dict(self.top)
        else: self.g.m.resolution_level = r
        return self.kw.get('num_tokens') if self.once else r


class Photos(X.Photos):
    """As in X22, but the loader's cut photo is made for every photo, and no part mask is needed."""
    def read(self, job):
        s, k = job; i, place = self.list[s][k]; q = self.L[s]._load_instance(k); assert q['filename'] == i and q['image'].dtype == np.uint8; rgb = q['image'].copy(); H, W = rgb.shape[:2]; K = q['intrinsics'].astype(np.float64).copy(); K[0] *= W; K[1] *= H
        d = np.where(q['depth_mask'] & np.isfinite(q['depth']), q['depth'], 0).astype(np.float32); ways = [('W', rgb, d, K)]
        if s != 'DIODE':
            p = self.L[s]._process_instance({a: (b.copy() if hasattr(b, 'copy') else b) for a, b in q.items()}); assert p.get('label_type') != 'invalid', (s, i); w, h = X.SIZE[s]; k2 = p['intrinsics'].numpy().astype(np.float64).copy(); k2[0] *= w; k2[1] *= h
            ways.append(('L', (p['image'].permute(1, 2, 0).numpy()*255).round().clip(0, 255).astype(np.uint8), np.where(p['depth_mask'].numpy(), p['depth'].numpy(), 0).astype(np.float32), k2))
        return s, k, i, place, ways


def lens(K): assert abs(K[0, 0]-1321.4) < .5 and abs(K[1, 1]-1321.7) < .5, K; K = K.copy(); K[0, 0], K[1, 1] = 1336., 1321.; return K


def rows(m, name, job, step):
    s, k, i, place, ways = job; out = []
    for level in ['low']+['mid']*bool(step and k % step == 0)+['top']*(k % 20 == 0):
        n = m.at(level)
        for frame, p, g, K in ways:
            out += [dict(set=s, id=i, place=place, model=name, frame=frame, level=level, cam=c, fed=list(p.shape[:2]), tokens=n, fov=o['fov_x'], fov_true=X.models.fov_from_K(K, p.shape[1]), last=False, **X.score(o['depth'], g)) for c, o in m(p, dict(U=None, K=K) | (dict(J=lens(K)) if s == 'DIODE' else {}), f'{s} {i} {frame} {level}').items()]
    out[-1]['last'] = True; return out


def timing(name):
    """Seconds per photo with W and L, by level, on made-up pictures as large as those of the sets; at the end the sum for the whole list."""
    m = Model(name); rng = np.random.default_rng(0); sizes = dict(NYUv2=(464, 624, 654), KITTI=(375, 1242, 652), ETH3D=(1365, 2048, 373), DDAD=(973, 1936, 1000), HAMMER=(832, 1856, 775), DIODE=(768, 1024, 771)) | {'iBims-1': (480, 640, 100)}; tot = dict(low=0, mid=0, top=0)
    for s, (h, w, n) in sizes.items():
        y, x = np.mgrid[:h, :w]; rgb = (np.stack([x/w*200, y/h*200, (x+y) % 60*3], -1)+rng.normal(0, 8, (h, w, 3))).clip(0, 255).astype(np.uint8); K = np.array([[.8*w, 0, w/2], [0, .8*w, h/2], [0, 0, 1.]]); g = np.where(rng.random((h, w)) < .3, 5, 0).astype(np.float32); W2, H2 = X.SIZE[s]; b = np.resize(rgb, (H2, W2, 3)); kb = np.array([[.9*W2, 0, W2/2], [0, .9*W2, H2/2], [0, 0, 1.]]); gb = np.resize(g, (H2, W2)); t = {}
        for level in LEVELS:
            m.at(level); v = []
            for _ in range(3):
                torch.cuda.synchronize(); a = time.time(); o = m(rgb, dict(U=None, K=K), 'made-up'); [X.score(z['depth'], g) for z in o.values()]
                if s != 'DIODE': q = m(b, dict(U=None, K=kb), 'made-up'); [X.score(z['depth'], gb) for z in q.values()]
                torch.cuda.synchronize(); v.append(time.time()-a)
            t[level] = min(v); tot[level] += n*t[level]
        print(f'{name} {s}: '+', '.join(f'{l} {x:.3f} s' for l, x in t.items())+'; middle depth U '+f'{np.nanmedian(o["U"]["depth"]):.3f}', flush=True)
    print(f'{name}: whole list, hours, without reading: '+', '.join(f'{l} {x/3600:.2f}' for l, x in tot.items())+f'; memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB'); return 0


def main(argc: int, *argv: str) -> int:
    name = argv[1]; assert name in NAMES
    if argv[2] == '--time': return timing(name)
    P = Photos(argv[2]); out, step = argv[3], int(argv[4]); part, parts = (int(x) for x in argv[5:7]) if argc > 6 else (0, 1); os.makedirs(out, exist_ok=True); path = f'{out}/{name}_{part}.jsonl'
    done = set()
    if os.path.exists(path):           # as in X22: a photo counts as done only with all its lines
        good = [x for x in open(path).read().split('\n')[:-1]]; done = {(r['set'], r['id']) for r in map(json.loads, good) if r['last']}; keep = [x for x in good if (lambda r: (r['set'], r['id']) in done)(json.loads(x))]; open(path, 'w').write(''.join(x+'\n' for x in keep))
    jobs = [(s, k) for s, v in P.list.items() for k in range(len(v)) if k//20 % parts == part and (s, v[k][0]) not in done]; jobs.sort(key=lambda j: j[1] % 20 != 0); m = Model(name); t0 = time.time(); torch.set_num_threads(4); wait = 0.
    with ThreadPoolExecutor(4) as ex, open(path, 'a') as f:
        for a in range(0, len(jobs), 12):
            b = time.time()
            for job in ex.map(P.read, jobs[a:a+12]): wait += time.time()-b; f.write(''.join(json.dumps(r)+'\n' for r in rows(m, name, job, step))); f.flush(); b = time.time()
            if a % 120 == 0: print(f'{name} {part}: {min(a+12, len(jobs))} of {len(jobs)} photos, {time.time()-t0:.0f} s, of which waiting for photos {wait:.0f} s', flush=True)
    print('DONE', name, part, len(jobs), 'photos', round(time.time()-t0), 's', flush=True); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
