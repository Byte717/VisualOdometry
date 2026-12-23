"""Convert DIMED's TUM-Ref (MoGe layout) to the panel format. usage: python prep_dimed_tum.py <TUM-Ref dir> <panel dir>"""
import json
import os
import sys

import numpy as np
from PIL import Image


def read_depth(p):
    im = Image.open(p); near, far = float(im.info['near']), float(im.info['far']); a = np.asarray(im).astype(np.float32)
    x = (a-1)/65533; d = near**(1-x)*far**x; d[(a == 0) | (a == 65535)] = 0
    return d.astype(np.float32)


def main(argc, *argv):
    src, out = argv[1:3]; os.makedirs(out, exist_ok=True)
    with open(f'{out}/index.jsonl', 'w') as f:
        for s in open(f'{src}/.index.txt').read().split():
            rgb = np.asarray(Image.open(f'{src}/{s}/image.jpg').convert('RGB')); d = read_depth(f'{src}/{s}/depth.png')
            K = np.array(json.load(open(f'{src}/{s}/meta.json'))['intrinsics'], np.float32); K[0] *= rgb.shape[1]; K[1] *= rgb.shape[0]
            n = s.replace('/', '__')+'.npz'; np.savez(f'{out}/{n}', rgb=rgb, depth=d, K=K)
            f.write(json.dumps(dict(id=s, family='TUM-Ref', scene=s.split('/')[0], npz=n))+'\n')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
