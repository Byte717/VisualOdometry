"""Block A2: does true-focal scale error grow when the view angle is halved? Plan: experiments/R4_final/A_lens/PLAN.md
usage: python lens.py <model> <out dir> <panel dir> ...   One JSON line per image and run; e = median ln(pred/truth) on the central crop's pixels."""
import json
import os
import sys
import time

import cv2
import numpy as np

import models


def choose(R, cap=110):
    """At most cap images: scenes evenly spread over the list, then frames evenly spread inside each scene."""
    by = {}; [by.setdefault(r['scene'], []).append(r) for r in R]; S = list(by.values()); S = [S[i] for i in sorted(set(np.linspace(0, len(S)-1, min(cap, len(S))).round().astype(int)))]; n = max(1, cap//len(S))
    return [v[i] for v in S for i in sorted(set(np.linspace(0, len(v)-1, min(n, len(v))).round().astype(int)))]


def main(argc, *argv):
    name, out = argv[1:3]; os.makedirs(out, exist_ok=True); m = models.load(name); path = f'{out}/{name}.jsonl'; done = {(r['set'], r['id']) for r in map(json.loads, open(path)) if r['var'] == 'END'} if os.path.exists(path) else set(); t0 = time.time(); k = 0
    with open(path, 'a') as f:
        for p in argv[3:]:
            s = os.path.basename(p.rstrip('/'))
            for r in choose([json.loads(x) for x in open(f'{p}/index.jsonl')]):
                if (s, r['id']) in done:
                    continue
                z = np.load(f"{p}/{r['npz']}"); x, g, K = z['rgb'], z['depth'], z['K'].astype(np.float32); h, w = x.shape[:2]; g = g if g.shape == (h, w) else cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST)
                th = np.radians(models.fov_from_K(K, w)); c = np.tan(th/4)/np.tan(th/2); x0, x1, y0, y1 = round(w*(1-c)/2), round(w*(1+c)/2), round(h*(1-c)/2), round(h*(1+c)/2); t = g[y0:y1, x0:x1]; M = np.empty_like(x); M[:] = x.reshape(-1, 3).mean(0).round().astype(np.uint8); M[y0:y1, x0:x1] = x[y0:y1, x0:x1]; Kc = K.copy(); Kc[0, 2] -= x0; Kc[1, 2] -= y0
                for var, img, q, cut in (('full', x, K, 1), ('full', x, None, 1), ('mask', M, K, 1), ('crop', x[y0:y1, x0:x1], Kc, 0), ('crop', x[y0:y1, x0:x1], None, 0)):
                    o = m.predict(np.ascontiguousarray(img), q); d = o['depth']; d = d if d.shape == img.shape[:2] else cv2.resize(d.astype(np.float32), img.shape[1::-1], interpolation=cv2.INTER_NEAREST); d = d[y0:y1, x0:x1] if cut else d
                    v = np.isfinite(d) & (d > 0) & np.isfinite(t) & (t > 0); f.write(json.dumps(dict(set=s, id=r['id'], scene=r['scene'], var=var, reg='U' if q is None else 'K', n=int(v.sum()), e=float(np.median(np.log(d[v]/t[v]))) if v.sum() >= 50 else None, fov=o['fov_x'], fov_gt=models.fov_from_K(Kc if not cut else K, img.shape[1])))+'\n')
                f.write(json.dumps(dict(set=s, id=r['id'], var='END'))+'\n'); f.flush(); k += 1
                if k % 50 == 0:
                    print(name, k, round(time.time()-t0), 's', flush=True)
    print('DONE', name, k, flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
