"""Convert a dataset in MoGe evaluation layout to the panel format through MoGe's own loader (recentres the axis, crops, resizes).
usage: python prep_mogeeval.py <dataset dir> <panel dir> <family> <width> <height> [scene depth in path=1] [key=value loader options]"""
import json
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import models

sys.path[:0] = [f'{models.CODE}/third_party/moge_pinned', f'{models.CODE}/third_party/utils3d_moge_pinned']
_p = types.ModuleType('pipeline')          # the loader's threading helper is not needed: its two stages are called directly
_p.Sequential = _p.Parallel = lambda *a, **k: None
_p.Buffer = lambda *a, **k: None
sys.modules['pipeline'] = _p
from moge.test.dataloader import EvalDataLoaderPipeline  # noqa: E402

L = None


def init(a, kw):
    global L
    L = EvalDataLoaderPipeline(*a, **kw)


def one(i):
    q = L._process_instance(L._load_instance(i))
    if q.get('label_type') == 'invalid':
        return None
    rgb = (q['image'].permute(1, 2, 0).numpy()*255).round().clip(0, 255).astype(np.uint8); h, w = rgb.shape[:2]
    d = np.where(q['depth_mask'].numpy(), q['depth'].numpy(), 0).astype(np.float32); K = q['intrinsics'].numpy().copy(); K[0] *= w; K[1] *= h
    return q['filename'], rgb, d, K


def main(argc, *argv):
    src, out, fam, w, h = argv[1], argv[2], argv[3], int(argv[4]), int(argv[5]); depth = int(argv[6]) if argc > 6 else 1
    kw = {k: (float(v) if v.replace('.', '', 1).isdigit() else v) for k, v in (x.split('=') for x in argv[7:])}
    os.makedirs(out, exist_ok=True); n = len(open(f'{src}/{kw.get("split", ".index.txt")}').read().split()); bad = 0
    with ProcessPoolExecutor(8, initializer=init, initargs=((src, w, h), kw)) as ex, open(f'{out}/index.jsonl', 'w') as f:
        for r in ex.map(one, range(n), chunksize=4):
            if r is None:
                bad += 1; continue
            s, rgb, d, K = r; z = s.replace('/', '__')+'.npz'; np.savez(f'{out}/{z}', rgb=rgb, depth=d, K=K)
            f.write(json.dumps(dict(id=s, family=fam, scene='/'.join(s.split('/')[:depth]), npz=z))+'\n')
    print(fam, n, 'invalid', bad)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
