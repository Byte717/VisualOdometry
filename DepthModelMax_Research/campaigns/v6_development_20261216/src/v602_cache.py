"""V602: extract the pixel-sample feature cache (depthModelMax/v6/cache.py) for one foundation over the V6 cohort.

Usage: v602_cache.py FOUNDATION views=orig|crops [buckets=train,dev,confirm] [limit=N] [device=mps]
FOUNDATION in {A.vitb, A.vitl, foundationgeo}. Resumable (skips existing view ids). 'crops' adds synthetic camera views:
train: 2 random crops per sample, dev/confirm: 1 crop (flagged view=crop; never used for ranking).
"""
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

TOKENS = {'depthpro2-l': None, 'A.vitl': 1800, 'A.vitb': 1800, 'foundationgeo': 1378}
CROP_FRACS = {'av2': {'train': [0.75, 0.55], 'dev': [0.65], 'confirm': [0.65]},
              'sunrgbd': {'train': [0.8, 0.65], 'dev': [0.7], 'confirm': [0.7]}}


def main(argc, *argv):
    import numpy as np
    import torch
    from depthModelMax.v6 import cache, campaign as C, data as D, foundations as FD
    from depthModelMax.v5 import backend
    name = argv[1]
    opts = dict(a.split('=', 1) for a in argv[2:argc])
    views = opts.get('views', 'orig')
    buckets = opts.get('buckets', 'train,dev,confirm').split(',')
    limit = int(opts.get('limit', 10 ** 9))
    device = backend.select_device(opts.get('device', 'mps'))
    out_dir = C.SCRATCH / 'cache' / name
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = C.CAMPAIGN / 'manifests' / f'cache_{name}.jsonl'
    done = {json.loads(l)['view_id'] for l in man_path.read_text().splitlines()} if man_path.exists() else set()
    fm = FD.load(name, device)
    recs = [r for r in D.manifest() if r['bucket'] in buckets]
    recs.sort(key=lambda r: r['id'])
    C.event('v602_start', foundation=name, views=views, n=len(recs), sha256=getattr(fm, 'sha256', None))
    t0, n_done, n_fail = time.time(), 0, 0
    for r in recs[:limit]:
        base_id = r['id']
        todo = []
        if views == 'orig':
            todo.append((base_id, None))
        else:
            for k, frac in enumerate(CROP_FRACS[r['dataset']][r['bucket']]):
                todo.append((f'{base_id}__crop{k}', frac))
        todo = [(v, f) for v, f in todo if v not in done]
        if not todo:
            continue
        rgb, depth = D.load_sample(D.sample_dir(r), base_id)
        K = tuple(r['K'])
        for vid, frac in todo:
            if frac is None:
                rgb_v, depth_v, K_v, off = rgb, depth, K, (0, 0)
            else:
                rng = np.random.default_rng(int(__import__('hashlib').sha256(vid.encode()).hexdigest()[:8], 16))
                rgb_v, depth_v, K_v, off = D.crop_view(rgb, depth, K, frac, rng)
            hi = 100.0 if r['dataset'] == 'av2' else 10.0
            res = cache.extract(fm, TOKENS[name], rgb_v, depth_v, K_v, vid, lo=0.1, hi=hi)
            if res is None:
                n_fail += 1
                with open(man_path, 'a') as fh:
                    fh.write(json.dumps({'view_id': vid, 'id': base_id, 'failed': True}) + '\n')
                continue
            np.savez_compressed(out_dir / f'{vid}.npz', **{k: (np.array(json.dumps(v)) if k == 'scalars' else v) for k, v in res.items()})
            meta = {k: r[k] for k in ('dataset', 'camera_id', 'group', 'bucket', 'heldout_camera') if k in r}
            with open(man_path, 'a') as fh:
                fh.write(json.dumps({'view_id': vid, 'id': base_id, 'view': 'orig' if frac is None else 'crop', 'crop_frac': frac,
                                     'crop_offset_yx': off, 'K_view': list(K_v), 'hw_view': list(depth_v.shape), **meta,
                                     'forward_s': res['scalars']['forward_s']}) + '\n')
            n_done += 1
            if n_done % 50 == 0:
                print(f'{name} {views} {n_done} done, {n_fail} failed, {time.time() - t0:.0f}s', flush=True)
    C.event('v602_end', foundation=name, views=views, done=n_done, failed=n_fail, seconds=time.time() - t0)
    print('finished', n_done, n_fail, time.time() - t0)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
