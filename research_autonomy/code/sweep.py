"""Round 3 GPU ideas: how does one model's metric scale move when only the presentation of the image changes?

usage: python sweep.py <model> <out dir> <panel dir=images per scene> ...
Every variant keeps the true depth of the pixels it shows. One JSON line per image and variant:
e = median ln(pred/truth) on the variant's own pixels; eb = the same for the base prediction on those pixels; dl = median ln(pred/base) there;
slope, icept = weighted fit pred = slope*base + icept (relative residuals); fov, fov_gt in degrees. Truth is used only for e and eb."""
import json
import os
import sys
import time

import cv2
import numpy as np

import models

PIPE = {
    'jpeg30': lambda x: jpeg(x, 30), 'jpeg60': lambda x: jpeg(x, 60),
    'half_area': lambda x: updown(x, cv2.INTER_AREA, cv2.INTER_LINEAR), 'half_lanczos': lambda x: updown(x, cv2.INTER_LANCZOS4, cv2.INTER_LANCZOS4),
    'sharpen': lambda x: np.clip(2.*x-cv2.GaussianBlur(x, (0, 0), 1.5).astype(np.float32), 0, 255).astype(np.uint8), 'blur': lambda x: cv2.GaussianBlur(x, (0, 0), 1.2),
    'gamma': lambda x: (255*(x/255.)**.7).astype(np.uint8), 'noise': lambda x: np.clip(x+np.random.default_rng(0).normal(0, 8, x.shape), 0, 255).astype(np.uint8),
}


def jpeg(x, q):
    return cv2.imdecode(cv2.imencode('.jpg', x, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def updown(x, a, b):
    h, w = x.shape[:2]; return cv2.resize(cv2.resize(x, (w//2, h//2), interpolation=a), (w, h), interpolation=b)


def boxes(h, w):
    c = lambda z: (round(w*(1-1/z)/2), round(h*(1-1/z)/2), round(w*(1+1/z)/2), round(h*(1+1/z)/2)); y, x, j, i = round(.25*h), round(.25*w), round(.05*h), round(.05*w)
    U = {'zoom1.25': c(1.25), 'zoom1.5': c(1.5), 'zoom2': c(2.), 'cut_top': (0, j, w, h), 'cut_bottom': (0, 0, w, h-j), 'cut_left': (i, 0, w, h), 'cut_right': (0, 0, w-i, h)}
    K = {'keep_top': (0, 0, w, h-y), 'keep_bottom': (0, y, w, h), 'keep_left': (0, 0, w-x, h), 'keep_right': (x, 0, w, h)}
    return U, K


def fit(p, b):
    """p = s*b + t with relative residuals, two rounds of trimming."""
    m = np.isfinite(p) & np.isfinite(b) & (p > 0) & (b > 0); p, b = p[m][::7].astype(np.float64), b[m][::7].astype(np.float64)
    for _ in range(3):
        if len(p) < 50:
            return None, None
        A = np.stack([np.ones_like(b), 1/b], 1); s, t = np.linalg.lstsq(A, p/b, rcond=None)[0]; r = np.abs(p/b-s-t/b); k = r <= np.quantile(r, .9)+1e-12; p, b = p[k], b[k]
    return float(s), float(t)


def med(p, g):
    m = np.isfinite(p) & (p > 0) & np.isfinite(g) & (g > 0); return float(np.median(np.log(p[m]/g[m]))) if m.sum() >= 50 else None


def main(argc, *argv):
    name, out = argv[1:3]; os.makedirs(out, exist_ok=True); path = f'{out}/{name}.jsonl'; done = {r['id'] for r in map(json.loads, open(path)) if r['var'] == 'END'} if os.path.exists(path) else set()
    rows = []
    for a in argv[3:]:
        p, n = a.rsplit('=', 1); by = {}
        for r in map(json.loads, open(f'{p}/index.jsonl')):
            by.setdefault(r['scene'], []).append(dict(r, panel=p))
        for v in by.values():
            rows += [v[i] for i in sorted(set(np.linspace(0, len(v)-1, min(int(n), len(v))).round().astype(int)))]
    m = models.load(name); like = isinstance(m, models.MoGeLike); t0 = time.time(); print(name, len(rows), 'images', flush=True)
    with open(path, 'a') as f:
        for k, r in enumerate(rows):
            if r['id'] in done:
                continue
            z = np.load(f"{r['panel']}/{r['npz']}"); x, g, K = z['rgb'], z['depth'], z['K'].astype(np.float32); h, w = x.shape[:2]; base = {}
            if g.shape != (h, w):
                g = cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST)

            def run(var, reg, img, box=(0, 0, w, h), flip=False, **kw):
                x0, y0, x1, y1 = box; q = K.copy(); q[0, 2] -= x0; q[1, 2] -= y0; a = np.ascontiguousarray(img[y0:y1, x0:x1]); o = m.predict(a, q if reg == 'K' else None, **kw); d = o['depth']
                d = d[:, ::-1] if flip else d
                if d.shape != a.shape[:2]:
                    d = cv2.resize(d.astype(np.float32), (x1-x0, y1-y0), interpolation=cv2.INTER_NEAREST)
                if var == 'base':
                    base[reg] = d
                b, t = base[reg][y0:y1, x0:x1], g[y0:y1, x0:x1]; s, c = fit(d, b)
                f.write(json.dumps(dict(id=r['id'], family=r['family'], scene=r['scene'], var=var, reg=reg, fov=o['fov_x'], fov_gt=models.fov_from_K(q, x1-x0), e=med(d, t), eb=med(b, t), dl=med(d, b), slope=s, icept=c, lpm=float(np.nanmedian(np.log(d)))))+'\n')

            run('base', 'U', x); run('base', 'K', x); run('hflip', 'U', x[:, ::-1], flip=True)
            for n in (600, 1200, 2400) if like else ():
                run(f'tok{n}', 'U', x, num_tokens=n)
            for n, fn in PIPE.items():
                run(n, 'U', fn(x))
            U, C = boxes(h, w)
            for n, b in U.items():
                run(n, 'U', x, b)
            for n, b in C.items():
                run(n, 'K', x, b)
            f.write(json.dumps(dict(id=r['id'], var='END'))+'\n'); f.flush()
            if k % 20 == 0:
                print(name, k, round(time.time()-t0), 's', flush=True)
    print('DONE', name, flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
