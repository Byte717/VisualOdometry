"""Repeats UniDepthV2's DIODE part of lens.py (Block A2). For the crop size 370 x 494 UniDepthV2's get_paddings rounds int(H*(W/H)) down to W-1, and the model returns a map one pixel wide; lens.py stretched it silently.
The repair: no padding inside the allowed aspect ratios, as the authors' later UniK3D code has it. Every other size gives the same map as before.
usage: python lens_repair.py <out jsonl> <DIODE panel dir>"""
import json
import sys

import cv2
import numpy as np

import lens
import models


def main(argc, *argv):
    out, p = argv[1:3]; m = models.load('unidepth_v2'); u = sys.modules[type(m.m).__module__]; old = u.get_paddings; n = dict(thin=0, same=0.); widths = {}
    with open(out, 'w') as f:
        for r in lens.choose([json.loads(x) for x in open(f'{p}/index.jsonl')]):
            z = np.load(f"{p}/{r['npz']}"); x, g, K = z['rgb'], z['depth'], z['K'].astype(np.float32); h, w = x.shape[:2]; g = g if g.shape == (h, w) else cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST)
            th = np.radians(models.fov_from_K(K, w)); c = np.tan(th/4)/np.tan(th/2); x0, x1, y0, y1 = round(w*(1-c)/2), round(w*(1+c)/2), round(h*(1-c)/2), round(h*(1+c)/2); t = g[y0:y1, x0:x1]; Kc = K.copy(); Kc[0, 2] -= x0; Kc[1, 2] -= y0
            for var, img, q, cut in (('full', x, K, 1), ('full', x, None, 1), ('crop', x[y0:y1, x0:x1], Kc, 0), ('crop', x[y0:y1, x0:x1], None, 0)):
                e = {}
                for how, fn in (('old', old), ('new', lambda s, b: ((0, 0, 0, 0), tuple(s)) if b[0] <= s[1]/s[0] <= b[1] else old(s, b))):
                    u.get_paddings = fn; o = m.predict(np.ascontiguousarray(img), q); d = o['depth']; raw = list(d.shape); d = d if d.shape == img.shape[:2] else cv2.resize(d.astype(np.float32), img.shape[1::-1], interpolation=cv2.INTER_NEAREST); d = d[y0:y1, x0:x1] if cut else d
                    v = np.isfinite(d) & (d > 0) & np.isfinite(t) & (t > 0); e[how] = float(np.median(np.log(d[v]/t[v]))) if v.sum() >= 50 else None; e[how+'_shape'] = raw
                f.write(json.dumps(dict(set='DIODE', id=r['id'], scene=r['scene'], var=var, reg='U' if q is None else 'K', n=int(v.sum()), e=e['new'], e_old=e['old'], shape_old=e['old_shape'], shape_new=e['new_shape'], fov=o['fov_x'], fov_gt=models.fov_from_K(Kc if not cut else K, img.shape[1])))+'\n')
    print('DONE', flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
