"""Pass a prepared panel through MoGe's evaluation loader geometry (recentre the optical axis, crop), so fresh families get the published input protocol.
usage: python recenter.py <panel in> <panel out> [comma-separated ids to exclude]"""
import json
import os
import sys

import numpy as np

import prep_mogeeval as pm


def main(argc, *argv):
    src, out = argv[1:3]; drop = set(argv[3].split(',')) if argc > 3 else set(); os.makedirs(out, exist_ok=True); L = object.__new__(pm.EvalDataLoaderPipeline); n = 0
    L.drop_max_depth = 1000.; L.depth_unit = None; L.max_segments = 100; L.min_seg_area = 1000; L.has_sharp_boundary = False
    with open(f'{out}/index.jsonl', 'w') as f:
        for r in map(json.loads, open(f'{src}/index.jsonl')):
            if r['id'] in drop:
                continue
            z = np.load(f"{src}/{r['npz']}"); rgb, d, K = z['rgb'], z['depth'], z['K'].astype(np.float32).copy(); h, w = d.shape; K[0] /= w; K[1] /= h; m = d > 0
            q = L._process_instance(dict(filename=r['id'], width=w, height=h, image=rgb, depth=np.where(m, d, 1).astype(np.float32), depth_mask=m, depth_mask_inf=np.zeros_like(m), intrinsics=K))
            assert q.get('label_type') != 'invalid', r['id']
            k = q['intrinsics'].numpy().copy(); k[0] *= w; k[1] *= h
            np.savez(f"{out}/{r['npz']}", rgb=(q['image'].permute(1, 2, 0).numpy()*255).round().clip(0, 255).astype(np.uint8), depth=np.where(q['depth_mask'].numpy(), q['depth'].numpy(), 0).astype(np.float32), K=k)
            f.write(json.dumps(r)+'\n'); n += 1
            if n <= 2:
                print(r['id'], 'K', z['K'].round(1).tolist(), '->', k.round(1).tolist(), 'valid', m.mean().round(3), q['depth_mask'].numpy().mean().round(3), 'median', np.median(d[m]).round(3), np.median(q['depth'].numpy()[q['depth_mask'].numpy()]).round(3))
    print(out, n)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
