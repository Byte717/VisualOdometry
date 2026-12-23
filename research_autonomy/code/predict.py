"""Run one model over a prepared panel and write one JSON line per image and regime (resumable).

usage: python predict.py <model> <panel dir> <out dir> [U,K,S] [--maps] [--mapsize=256] [--focal=<json: scene or image id -> focal in pixels>]   S = that focal, principal point at the centre
Panel: <dir>/index.jsonl with {id, family, scene, npz}; npz holds rgb (H,W,3 uint8), depth (h,w float32 m, 0 = none), K (3x3, rgb pixels).
e_med = median ln(pred/gt); rel = raw AbsRel; al = AbsRel after median scaling. Truth is used only for scoring.
A map of the wrong shape or without a usable value stops the run (depth_guard.BadDepth) before its line is written.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

import depth_guard
import models


def score(d, g, hw=None, model='map to score', where=None):
    """d must have the shape of the truth g. Only if the truth is kept at another size than the photo: give the photo's size as hw; d must then have that shape and is read at the truth's pixels."""
    d = depth_guard.require(d, hw or g.shape, model, where)
    if d.shape != g.shape:         # nearest keeps depth edges unmixed
        d = cv2.resize(d, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    gt = np.isfinite(g) & (g > 0); m = gt & np.isfinite(d) & (d > 0)
    if m.sum() < 50:
        return None
    p, t = d[m].astype(np.float64), g[m].astype(np.float64); r = np.log(p/t); e = float(np.median(r))
    return dict(e_med=e, e_mean=float(r.mean()), rel=float(np.mean(np.abs(p-t)/t)), al=float(np.mean(np.abs(p*np.exp(-e)-t)/t)), d1=float(np.mean(np.maximum(p/t, t/p) < 1.25)),
                lz=float(np.log(t).mean()), lp=float(np.log(p).mean()), n=int(m.sum()), cov=float(m.sum()/gt.sum()))


def main(argc, *argv):
    name, panel, out = argv[1:4]; regs = argv[4].split(',') if argc > 4 and not argv[4].startswith('--') else ['U', 'K']
    maps = '--maps' in argv; foc = next((json.load(open(a[8:])) for a in argv if a.startswith('--focal=')), {}); os.makedirs(out, exist_ok=True); path = f'{out}/{name}.jsonl'
    done = {(r['id'], r['reg']) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    rows = [json.loads(x) for x in open(f'{panel}/index.jsonl')]; m = models.load(name); t0 = time.time(); n = 0; ms = next((int(a[10:]) for a in argv if a.startswith('--mapsize=')), 256)
    with open(path, 'a') as f:
        for r in rows:
            todo = [q for q in regs if (r['id'], q) not in done and (q != 'S' or foc.get(r['id'], foc.get(r['scene'])))]
            if not todo:
                continue
            z = np.load(f"{panel}/{r['npz']}")
            for q in todo:
                h0, w0 = z['rgb'].shape[:2]; F = foc.get(r['id'], foc.get(r['scene']))
                at = f"{r['id']} (setting {q}, file {os.path.basename(panel.rstrip('/'))}/{r['npz']})"
                try:
                    o = m.predict(z['rgb'], {'U': None, 'K': z['K'], 'S': np.array([[F, 0, w0/2], [0, F, h0/2], [0, 0, 1]], np.float32) if F else None}[q])
                except depth_guard.BadDepth as e:
                    e.where = at; raise
                s = score(o['depth'], z['depth'], (h0, w0), name, at)
                f.write(json.dumps(dict(id=r['id'], family=r['family'], scene=r['scene'], reg=q, fov=o['fov_x'], fov_gt=models.fov_from_K(z['K'], z['rgb'].shape[1]), lpm=float(np.nanmedian(np.log(o['depth']))), **(s or dict(fail=True))))+'\n')
                if maps:
                    h, w = depth_guard.saved_hw((h0, w0), ms); os.makedirs(f'{out}/maps/{name}_{q}', exist_ok=True)
                    np.save(f"{out}/maps/{name}_{q}/{r['id'].replace('/', '__')}.npy", cv2.resize(o['depth'], (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float16))
            n += 1
            if n % 50 == 0:
                f.flush(); print(name, n, len(rows), round((time.time()-t0)/n, 3), 's/img', flush=True)
    print('DONE', name, n, round(time.time()-t0), 's', flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
