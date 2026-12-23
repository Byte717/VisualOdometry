"""Block D targets. For every training frame make V views (recentred, random zoom and aspect), run frozen MoGe-2 without intrinsics and store
t = ln(metric scale the frozen geometry needs) = ln S_moge2 - e_med. usage: python scale_targets.py <out npz dir> <views> <index dir...>"""
import hashlib
import json
import os
import sys

import cv2
import numpy as np
import torch

import models
from predict import score


def view(z, rng, first):
    """Crop around the principal point so the camera stays centred; returns rgb, depth."""
    rgb, d, K = z['rgb'], z['depth'], z['K']; h, w = d.shape; cx, cy = K[0, 2], K[1, 2]; hw, hh = min(cx, w-cx), min(cy, h-cy)
    if not first:
        s, a = np.exp(rng.uniform(np.log(.45), 0)), np.exp(rng.uniform(-np.log(1.8), np.log(1.8))); hw2, hh2 = hw*s*np.sqrt(a), hh*s/np.sqrt(a); k = min(1, hw/hw2, hh/hh2); hw, hh = hw2*k, hh2*k
    x0, x1, y0, y1 = [int(round(v)) for v in (cx-hw, cx+hw, cy-hh, cy+hh)]; x0, y0 = max(x0, 0), max(y0, 0); return rgb[y0:y1, x0:x1], d[y0:y1, x0:x1]


def main(argc, *argv):
    out, V, src = argv[1], int(argv[2]), argv[3:]; os.makedirs(out, exist_ok=True); m = models.load('moge2'); n = 0
    with open(f'{out}/index.jsonl', 'w') as f:
        for s in src:
            for r in map(json.loads, open(f'{s}/index.jsonl')):
                z = np.load(f"{s}/{r['npz']}"); z = dict(rgb=z['rgb'], depth=z['depth'], K=z['K']); rng = np.random.default_rng(int(hashlib.sha256(r['id'].encode()).hexdigest()[:8], 16))
                for v in range(V):
                    rgb, d = view(z, rng, v == 0)
                    if min(rgb.shape[:2]) < 120 or (d > 0).sum() < 100:
                        continue
                    x = torch.from_numpy(rgb.copy()).cuda().permute(2, 0, 1).float()/255
                    with torch.inference_mode():
                        o = m.m.infer(x, num_tokens=2400, apply_mask=False, use_fp16=True)
                    q = score(o['depth'].float().cpu().numpy(), d)
                    if q is None:
                        continue
                    k = 640/max(rgb.shape[:2]); im = cv2.resize(rgb, None, fx=min(k, 1), fy=min(k, 1), interpolation=cv2.INTER_AREA) if k < 1 else rgb; p = f"{r['npz'][:-4]}_v{v}.jpg"
                    cv2.imwrite(f'{out}/{p}', im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]); f.write(json.dumps(dict(id=r['id'], v=v, img=p, family=r['family'], scene=r['scene'], e=q['e_med'], al=q['al'], n=q['n'], fov=float(np.degrees(2*np.arctan(rgb.shape[1]/2/z['K'][0, 0])))))+'\n'); n += 1
                    if n % 500 == 0:
                        f.flush(); print(n, flush=True)
    print('DONE', n)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
