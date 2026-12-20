"""V6S2-02b: pixel-sample feature cache for session-2 datasets (writes manifests/cache2_<foundation>.jsonl; session-1 manifests untouched).
Usage: s2_02_cache.py FOUNDATION datasets=arkitscenes[,tum,sunrgbd2] buckets=train,dev [limit=N] [device=mps]   (resumable)"""
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
TOKENS = {'A.vitl': 1800, 'A.vitb': 1800, 'foundationgeo': 1378}


def main(argc, *argv):
    import numpy as np
    from depthModelMax.v6 import cache, campaign as C, data as D, foundations as FD, s2cohort as S2
    from depthModelMax.v5 import backend
    name = argv[1]
    o = dict(a.split('=', 1) for a in argv[2:argc])
    dsets = o.get('datasets', 'arkitscenes').split(',')
    buckets = o.get('buckets', 'train,dev').split(',')
    assert 'final' not in buckets, 'the final partition is locked'
    limit = int(o.get('limit', 10 ** 9))
    device = backend.select_device(o.get('device', 'mps'))
    out_dir = C.SCRATCH / 'cache' / name
    man_path = C.CAMPAIGN / 'manifests' / f'cache2_{name}.jsonl'
    done = {json.loads(l)['view_id'] for l in man_path.read_text().splitlines()} if man_path.exists() else set()
    fm = FD.load(name, device)
    recs = [r for r in D.manifest(tuple(dsets)) if r['bucket'] in buckets]
    recs.sort(key=lambda r: r['id'])
    C.event('v6s2_cache_start', foundation=name, datasets=dsets, buckets=buckets, n=len(recs))
    t0, n_done, n_fail = time.time(), 0, 0
    for r in recs[:limit]:
        if r['id'] in done:
            continue
        rgb, depth = D.load_sample(D.sample_dir(r), r['id'])
        res = cache.extract(fm, TOKENS[name], rgb, depth, tuple(r['K']), r['id'], lo=0.1, hi=S2.HI[r['dataset']])
        if res is None:
            n_fail += 1
            with open(man_path, 'a') as fh:
                fh.write(json.dumps({'view_id': r['id'], 'id': r['id'], 'failed': True}) + '\n')
            continue
        np.savez_compressed(out_dir / f"{r['id']}.npz", **{k: (np.array(json.dumps(v)) if k == 'scalars' else v) for k, v in res.items()})
        meta = {k: r[k] for k in ('dataset', 'camera_id', 'group', 'bucket', 'heldout_camera') if k in r}
        with open(man_path, 'a') as fh:
            fh.write(json.dumps({'view_id': r['id'], 'id': r['id'], 'view': 'orig', 'crop_frac': None, 'K_view': list(r['K']), 'hw_view': list(depth.shape), **meta,
                                 'forward_s': res['scalars']['forward_s']}) + '\n')
        n_done += 1
        if n_done % 50 == 0:
            print(f'{name} {n_done} done, {n_fail} failed, {time.time() - t0:.0f}s', flush=True)
    C.event('v6s2_cache_end', foundation=name, datasets=dsets, done=n_done, failed=n_fail, seconds=time.time() - t0)
    print('finished', n_done, n_fail, time.time() - t0)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
