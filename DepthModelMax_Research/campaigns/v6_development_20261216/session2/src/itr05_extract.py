"""ITR-05 exact re-solve extraction. For each view of a capped subset (<= cap per family, train+dev buckets, originals) and one foundation: ONE forward pass, then EXACT geometry solves
(shift re-solved at the given focal; true K never read) at log f = mid + d, d in {-0.15,-0.075,0,0.075,0.15}, with mid = 0.5 (log f_u[A.vitl] + log f_u[foundationgeo]) from the foundations' OWN
solver focals (deployable). The sampled pixels are the cache pixels (same record-id seeding). Consensus focals are later located on this grid by linear interpolation in log f
(GT-free; clipping, if any, is toward `mid`, never toward the true focal).
Usage: itr05_extract.py FOUNDATION [cap=120]"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
TOKENS = {'A.vitl': 1800, 'A.vitb': 1800, 'foundationgeo': 1378}
OFFS = [-0.15, -0.075, 0.0, 0.075, 0.15]


def main(argc, *argv):
    import numpy as np
    import torch
    from depthModelMax.v6 import cache, campaign as C, data as D, foundations as FD, s2cohort as S2
    from depthModelMax.v5 import backend
    name = argv[1]
    cap = int(dict(a.split('=', 1) for a in argv[2:argc]).get('cap', 120))
    device = backend.select_device('mps')
    fm = FD.load(name, device)
    recs = [r for r in D.manifest(('av2', 'sunrgbd', 'arkitscenes', 'tum')) if r['bucket'] in ('train', 'dev')]
    sel = []
    for fam in sorted({S2.family_of(r['dataset'], r['camera_id']) for r in recs}):
        rr = [r for r in recs if S2.family_of(r['dataset'], r['camera_id']) == fam]
        sel += D.stable_pick(rr, lambda r: r['id'], cap, 'itr05')
    out_dir = C.SCRATCH / 'cache_itr05' / name
    out_dir.mkdir(parents=True, exist_ok=True)
    man = C.CAMPAIGN / 'session2' / 'manifests' / f'itr05_{name}.jsonl'
    done = {json.loads(l)['id'] for l in man.read_text().splitlines()} if man.exists() else set()
    focal_of = lambda f, vid: json.loads(str(np.load(C.SCRATCH / 'cache' / f / f'{vid}.npz')['scalars']))['focal_u']
    t0, n = time.time(), 0
    for r in sel:
        if r['id'] in done:
            continue
        rgb, depth = D.load_sample(D.sample_dir(r), r['id'])
        h, w = depth.shape
        hi = S2.HI[r['dataset']]
        gt = torch.from_numpy(depth.astype(np.float32))
        mask = (gt >= 0.1) & (gt <= hi) & torch.isfinite(gt)
        if int(mask.sum()) < 200:
            continue
        rng = np.random.default_rng(int(hashlib.sha256(r['id'].encode()).hexdigest()[:8], 16))
        flat = torch.nonzero(mask.flatten()).squeeze(1).numpy()
        pick = np.sort(rng.choice(flat, min(cache.N_PIX, len(flat)), replace=False))
        try:
            mid = 0.5 * (math.log(focal_of('A.vitl', r['id'])) + math.log(focal_of('foundationgeo', r['id'])))
        except Exception:
            continue
        img, Kf = cache.feed(rgb, depth, tuple(r['K']))
        raw = fm.raw(img, TOKENS[name])
        idx = torch.from_numpy(pick)
        grid, fails = [], 0
        for d in OFFS:
            lg, m = cache.depth_at(fm, raw, None, Kf, math.exp(mid + d), (h, w), idx, 'lm')
            if lg is None:
                lg = np.full(len(pick), np.nan, np.float32); fails += 1
            grid.append(lg)
        np.savez_compressed(out_dir / f"{r['id']}.npz", logD_grid=np.stack(grid), mid=mid, gt=depth.flatten()[pick].astype(np.float32))
        with open(man, 'a') as fh:
            fh.write(json.dumps({'id': r['id'], 'mid': mid, 'solve_failures': fails, 'bucket': r['bucket'], 'dataset': r['dataset']}) + '\n')
        n += 1
        if n % 100 == 0:
            print(name, n, f'{time.time() - t0:.0f}s', flush=True)
    print('done', name, n, time.time() - t0)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
