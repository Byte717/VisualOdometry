"""ITR-04 paired CENTRED-crop extraction. For every selected original view (cached) a centred crop keeping `frac` of each side is processed by the same pipeline; the GT pixels used are EXACTLY
the original cache pixels that fall inside the crop window (same corresponding valid pixels), so original-vs-crop comparisons are pixel-matched. Principal point displacement is recorded (K_view).
Writes cache2_<f>.jsonl entries with view='crop' (view_id '<id>__c<pct>'; session-1 and session-2 'orig' loaders ignore them).
Usage: itr04_extract.py FOUNDATION buckets=dev[,train] [frac=0.7] [limit=N]"""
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
    buckets, frac, limit = o.get('buckets', 'dev').split(','), float(o.get('frac', 0.7)), int(o.get('limit', 10 ** 9))
    assert 'final' not in buckets and 'confirm' not in buckets
    suffix = f'__c{int(round(frac * 100))}'
    fm = FD.load(name, backend.select_device('mps'))
    man_path = C.CAMPAIGN / 'manifests' / f'cache2_{name}.jsonl'
    existing = [json.loads(l) for l in man_path.read_text().splitlines()] if man_path.exists() else []
    done = {m['view_id'] for m in existing}
    orig = {m['view_id']: m for m in existing if m.get('view') == 'orig'}
    s1 = C.CAMPAIGN / 'manifests' / f'cache_{name}.jsonl'
    for l in s1.read_text().splitlines():
        m = json.loads(l)
        if not m.get('failed') and m['view'] == 'orig':
            orig[m['view_id']] = m
    recs = {r['id']: r for r in D.manifest(('av2', 'sunrgbd', 'arkitscenes', 'tum'))}
    todo = sorted(v for v, m in orig.items() if m['bucket'] in buckets and v in recs and v + suffix not in done)[:limit]
    t0, n = time.time(), 0
    for vid in todo:
        r = recs[vid]
        z = np.load(C.SCRATCH / 'cache' / name / f'{vid}.npz')
        yx = z['yx']
        rgb, depth = D.load_sample(D.sample_dir(r), vid)
        h, w = depth.shape
        ch, cw = int(round(h * frac)), int(round(w * frac))
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        rows = np.clip((yx[:, 0] * h).astype(int), 0, h - 1); cols = np.clip((yx[:, 1] * w).astype(int), 0, w - 1)
        inside = (rows >= y0) & (rows < y0 + ch) & (cols >= x0) & (cols < x0 + cw)
        if inside.sum() < 200:
            continue
        flat_crop = (rows[inside] - y0) * cw + (cols[inside] - x0)
        K = tuple(r['K']); Kc = (K[0], K[1], K[2] - x0, K[3] - y0)
        res = cache.extract(fm, TOKENS[name], rgb[y0:y0 + ch, x0:x0 + cw], depth[y0:y0 + ch, x0:x0 + cw], Kc, vid + suffix, lo=0.1, hi=S2.HI[r['dataset']], pick=np.sort(flat_crop))
        if res is None:
            continue
        # store the orig-pixel correspondence (indices into the orig cache's pixel list, ordered like the sorted crop picks)
        order = np.argsort(flat_crop)
        res['orig_pixel_index'] = np.nonzero(inside)[0][order].astype(np.int32)
        np.savez_compressed(C.SCRATCH / 'cache' / name / f'{vid + suffix}.npz', **{k: (np.array(json.dumps(v)) if k == 'scalars' else v) for k, v in res.items()})
        meta = {k: r[k] for k in ('dataset', 'camera_id', 'group', 'bucket', 'heldout_camera') if k in r}
        with open(man_path, 'a') as fh:
            fh.write(json.dumps({'view_id': vid + suffix, 'id': vid, 'view': 'crop', 'crop_frac': frac, 'crop_offset_yx': [y0, x0], 'K_view': list(Kc), 'hw_view': [ch, cw], **meta}) + '\n')
        n += 1
        if n % 100 == 0:
            print(name, n, len(todo), f'{time.time() - t0:.0f}s', flush=True)
    print('done', name, n, time.time() - t0)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
