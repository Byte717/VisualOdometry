"""ZEDD public validation scenes -> panel. One image per scene: F16, focus run 5 (middle of 9), fixed before looking.
usage: python prep_zedd.py <raw dir> <panel dir> [inspect]"""
import json
import os
import re
import sys

import cv2
import numpy as np
from remotezip import RemoteZip

U = 'https://huggingface.co/datasets/venkatsubra/ZEDD/resolve/main/ZEDD.zip'


def main(argc, *argv):
    raw, out = argv[1:3]; os.makedirs(raw, exist_ok=True); os.makedirs(out, exist_ok=True)
    with RemoteZip(U) as z:
        for i in z.infolist():
            n = i.filename.split('tmp_zedd_release_upload/', 1)[-1]
            if '.cache' in n or i.is_dir():
                continue
            if n == 'metadata.txt' or re.match(r'val/val_\d+/gt/', n) or re.match(r'val/val_\d+/focus_stack/img_run_5_.*F16', n):
                p = os.path.join(raw, n)
                if not os.path.exists(p):
                    os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(z.read(i))
    sc = sorted(os.listdir(f'{raw}/val')); print(len(sc), 'scenes'); print(open(f'{raw}/metadata.txt').read()[:1500] if os.path.exists(f'{raw}/metadata.txt') else 'no metadata')
    s = f'{raw}/val/{sc[0]}'; print(os.listdir(s+'/gt'), os.listdir(s+'/focus_stack')); print(open(s+'/gt/K.txt').read())
    d = np.load(s+'/gt/depth.npy'); im = cv2.imread(s+'/focus_stack/'+os.listdir(s+'/focus_stack')[0]); print(d.shape, d.dtype, np.nanpercentile(d[np.isfinite(d) & (d > 0)], [1, 50, 99]), (d > 0).mean(), im.shape)
    if argc > 3:
        return 0
    with open(f'{out}/index.jsonl', 'w') as f:
        for q in sc:
            s = f'{raw}/val/{q}'; K = np.loadtxt(s+'/gt/K.txt').reshape(3, 3).astype(np.float32); d = np.load(s+'/gt/depth.npy').astype(np.float32).squeeze()
            im = cv2.imread(s+'/focus_stack/'+os.listdir(s+'/focus_stack')[0])[..., ::-1]; h, w = im.shape[:2]; k = 1024/max(h, w); H, W = round(h*k), round(w*k)
            assert abs(d.shape[1]/d.shape[0]-w/h) < .01, (d.shape, im.shape)
            dh, dw = d.shape; assert abs(K[0, 2]/dw-.5) < .1, ('K resolution', K, dw)   # K is given at depth-map resolution
            rgb = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA); d = np.where(np.isfinite(d) & (d > 0), d, 0); d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
            K = K.copy(); K[0] *= W/dw; K[1] *= H/dh
            np.savez(f'{out}/{q}.npz', rgb=rgb, depth=d, K=K); f.write(json.dumps(dict(id=q, family='ZEDD', scene=q, npz=q+'.npz'))+'\n')
            print(q, rgb.shape, 'valid %.2f' % (d > 0).mean(), 'p5/50/95', np.percentile(d[d > 0], [5, 50, 95]).round(2), 'fx/W %.3f cx %.3f cy %.3f' % (K[0, 0]/W, K[0, 2]/W, K[1, 2]/H))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
