"""X24 follow-up (FOLLOWUP_PP.md): UniK3D-L with the true camera on X24's 56 KITTI photos, principal point by X22's convention (A: K =
intrinsics x (W, H)) and by X24's (B: cx = uW - .5), alternating photo by photo in one process.
usage: python pp_check.py <sample.json> <out.jsonl>          (run under `timeout 70`; one flushed line per map)
Environment: VO (default /common/users/$USER/vo)."""
import hashlib
import json
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x24_io as io24  # noqa: E402

VO = os.environ.get('VO', f"/common/users/{os.environ.get('USER', '')}/vo")


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main(argc: int, *argv: str) -> int:
    if argc != 3:
        print(__doc__); return 2
    import torch
    if not torch.cuda.is_available():
        print('no GPU'); return 2
    sys.path.insert(0, f'{VO}/code/ra')
    import models
    t0 = time.time()
    m = models.load('unik3d', 'cuda')
    photos = [p for p in json.load(open(argv[1]))['photos'] if p['set'] == 'KITTI']
    assert len(photos) == 56
    f = open(argv[2], 'w')

    def put(d):
        f.write(json.dumps(d) + '\n'); f.flush()
    put(dict(run='start', time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), host=socket.gethostname(), gpu=torch.cuda.get_device_name(0),
             torch=torch.__version__, load_s=round(time.time() - t0, 1), code={'pp_check.py': sha(__file__), 'x24_io.py': sha(io24.__file__),
                                                                                 'models.py': sha(models.__file__)}))
    for p in photos:
        rgb, truth, Kn, K_b = io24.read_photo(os.path.join(VO, 'data/moge_eval/KITTI', p['id']))
        h, w = rgb.shape[:2]
        K_a = np.array([[Kn[0, 0]*w, Kn[0, 1]*w, Kn[0, 2]*w], [0.0, Kn[1, 1]*h, Kn[1, 2]*h], [0.0, 0.0, 1.0]])
        assert abs((K_a[0, 2] - K_b[0, 2]) - .5) < 1e-9 and abs((K_a[1, 2] - K_b[1, 2]) - .5) < 1e-9
        for arm, K in (('A', K_a), ('B', K_b)):
            t = time.time()
            o = m.predict(rgb, K, where=f'KITTI/{p["id"]}/{arm}')
            e, n, nt, cover = io24.score(o['depth'], truth)
            put(dict(set='KITTI', id=p['id'], arm=arm, e=e, n=n, n_truth=nt, cover=cover, cx=float(K[0, 2]), cy=float(K[1, 2]), sec=round(time.time() - t, 3)))
    put(dict(run='end', seconds=round(time.time() - t0, 1)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
