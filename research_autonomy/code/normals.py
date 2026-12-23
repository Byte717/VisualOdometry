"""Save MoGe-2-normal point maps, predicted normals and focal at low resolution, for the idea "read the focal error from the normal head".
usage: python normals.py <out dir> <panel dir=images per scene> ...   (same image choice as sweep.py)"""
import json
import os
import sys

import cv2
import numpy as np
import torch

import models


def main(argc, *argv):
    out = argv[1]; os.makedirs(out, exist_ok=True); m = models.load('moge2_normal'); idx = open(f'{out}/index.jsonl', 'w')
    for a in argv[2:]:
        p, n = a.rsplit('=', 1); by = {}
        for r in map(json.loads, open(f'{p}/index.jsonl')):
            by.setdefault(r['scene'], []).append(r)
        for v in by.values():
            for i in sorted(set(np.linspace(0, len(v)-1, min(int(n), len(v))).round().astype(int))):
                r = v[i]; z = np.load(f"{p}/{r['npz']}"); h, w = z['rgb'].shape[:2]; x = torch.from_numpy(z['rgb']).cuda().permute(2, 0, 1).float()/255
                with torch.inference_mode():
                    o = m.m.infer(x, num_tokens=1200, apply_mask=False, use_fp16=False)
                k = 256/max(h, w); s = (round(w*k), round(h*k)); q = r['id'].replace('/', '__')+'.npz'
                np.savez_compressed(f'{out}/{q}', points=cv2.resize(o['points'].float().cpu().numpy(), s, interpolation=cv2.INTER_NEAREST), normal=cv2.resize(o['normal'].float().cpu().numpy(), s, interpolation=cv2.INTER_NEAREST).astype(np.float16),
                                    mask=cv2.resize(o['mask'].cpu().numpy().astype(np.uint8), s, interpolation=cv2.INTER_NEAREST), intrinsics=o['intrinsics'].float().cpu().numpy(), K=z['K'], hw=np.array([h, w]))
                idx.write(json.dumps(dict(id=r['id'], family=r['family'], scene=r['scene'], file=q))+'\n'); idx.flush()
        print('DONE', p, flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
