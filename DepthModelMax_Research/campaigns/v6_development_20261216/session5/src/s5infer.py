"""S5: frozen-foundation inference cache for the multi-view diagnostics. For every view: predicted metric depth at the fed grid (short side 384) for the unknown-camera regime (U, the
foundation's own focal/shift) and the known-camera regime (K, true focal), float16, plus solver scalars. Usage: s5infer.py foundation=A.vitb [subset=all|diag] [limit=N]"""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S
from depthModelMax.v6 import foundations as FD, cache as CA, data as D
from depthModelMax.v5 import backend


def view_ids(subset):
    if subset == 'ark':
        return sorted(S.ark_records())
    ids = []
    for p in S.av2_pairs():
        ids += [p['anchor'], p['partner']]
    ids = list(dict.fromkeys(ids))
    if subset == 'diag':
        keep = {p['anchor'] for p in S.av2_pairs() if int(hashlib.sha256(p['anchor'].encode()).hexdigest()[:4], 16) % 3 == 0}
        keep_p = {p['partner'] for p in S.av2_pairs() if p['anchor'] in keep}
        ids = [i for i in ids if i in keep or i in keep_p]
    ids += sorted(S.eth3d_records())
    return ids


def main(argc, *argv):
    o = dict(a.split('=', 1) for a in argv[1:argc])
    name, subset, limit = o['foundation'], o.get('subset', 'all'), int(o.get('limit', 10 ** 9))
    device = backend.select_device('mps')
    fm = FD.load(name, device)
    out = S.CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    ids = [i for i in view_ids(subset)][:limit]
    t0, n = time.time(), 0
    for k, vid in enumerate(ids):
        p = S.pred_path(name, vid)
        if p.exists():
            continue
        v = S.load_view(vid)
        h, w = v['hw']
        img, Kf = CA.feed(v['rgb'], np.zeros((h, w), np.float32), v['K'])
        fh, fw = img.shape[-2:]
        raw = fm.raw(img, S.TOKENS[name])
        f_true = D.moge_focal(Kf, fh, fw)
        mu = fm.metric(raw, None, 'lm')
        mk = fm.metric(raw, None, 'lm', focal=f_true)
        if mu['depth'] is None or mk['depth'] is None:
            np.savez_compressed(p, failed=np.array(True)); continue
        def pack(m):
            d = m['depth'].numpy(); ok = (m['valid_raw'].numpy()) & np.isfinite(d) & (d > 0)
            return np.where(ok, d, 0).astype(np.float16), ok
        dU, oU = pack(mu); dK, oK = pack(mk)
        np.savez_compressed(p, dU=dU, dK=dK, oU=oU, oK=oK, K_fed=np.array(Kf), hw_fed=np.array([fh, fw]), focal_u=mu['focal'], shift_u=mu['shift'], shift_k=mk['shift'], f_true=f_true,
                            mask_mean=float(raw['mask'].mean()))
        n += 1
        if n % 100 == 0:
            print(name, n, len(ids), f'{time.time() - t0:.0f}s', flush=True)
    print('done', name, n, 'new views', f'{time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
