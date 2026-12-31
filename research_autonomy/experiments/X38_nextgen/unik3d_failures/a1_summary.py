"""Step 1: the photos unik3d_U failed on vs a sample of the ones it labelled. CPU, reads only. Prints JSON lines."""
import collections
import io
import json
import os
import random
import sys

import numpy as np
from PIL import Image

NG = sys.argv[1]; CODE = sys.argv[2]; OUT = sys.argv[3]
sys.path.insert(0, f'{CODE}/nextgen'); sys.path.insert(0, CODE)
import shards  # noqa: E402

T = ['moge2', 'foundationgeo', 'metricanything_pointmap', 'unidepth_v2', 'moge2_vitb', 'unik3d']


def main(argc: int, *argv: str) -> int:
    ld = shards.label_dir(NG, 'unik3d', 'U'); allf = shards.read_jsonl(f'{ld}/failures.jsonl'); fails = shards.read_failures(ld)
    done = shards.read_done(ld)
    print('ALL_FAIL_LINES', len(allf), 'COUNTED (run matches done line)', len(fails), 'DONE_SHARDS', len(done), 'PHOTOS', sum(r['photos'] for r in done.values()), flush=True)
    print('REASONS', collections.Counter(r['reason'].split(' (')[0][:40] for r in fails).most_common(), flush=True)
    nv = {(int(r['shard']), r['key']) for r in fails if r['reason'].startswith('no valid pixel')}
    fv = {(int(r['shard']), r['key']) for r in fails if r['reason'].startswith('field of view')}
    print('PER_SHARD_NOVALID', sorted(collections.Counter(s for s, _ in nv).items()), flush=True)
    tdone = {t: shards.read_done(shards.label_dir(NG, t, 'U')) for t in T}
    rng = random.Random(0); rows = []
    for s in sorted(done):
        im = shards.ImageShard(shards.image_shard(NG, s)); keys = im.keys()
        bad = [k for k in keys if (s, k) in nv or (s, k) in fv]; good = rng.sample([k for k in keys if (s, k) not in nv and (s, k) not in fv], 12)
        lab = {t: shards.LabelShard(shards.label_shard(NG, t, 'U', s)) for t in T if s in tdone[t]}
        lk = {t: set(l.keys()) for t, l in lab.items()}
        for k in bad+good:
            meta = json.loads(im.read(f'{k}.json')); jpg = im.read(f'{k}.jpg')
            with Image.open(io.BytesIO(jpg)) as p:
                mode = p.mode; exo = p.getexif().get(0x0112); rgb = np.asarray(p.convert('RGB')).astype(np.int16)
            gray = int(np.abs(rgb[..., 0]-rgb[..., 1]).max() <= 3 and np.abs(rgb[..., 1]-rgb[..., 2]).max() <= 3)
            y = rgb.mean(-1)
            r = dict(shard=s, key=k, cls='novalid' if (s, k) in nv else 'fov' if (s, k) in fv else 'pass', w=meta['w'], h=meta['h'], w0=meta.get('w0'), h0=meta.get('h0'),
                     mode=mode, exif_orient=exo, gray=gray, mean=float(y.mean()), std=float(y.std()), sat=float((y > 250).mean()), dark=float((y < 5).mean()),
                     fov_exif=meta.get('fov_x_exif'), stratum=meta.get('stratum'), fov_rule=meta.get('fov_rule'))
            for t, l in lab.items():
                if k in lk[t]:
                    d = l.get(k); v = d['valid'] == 1
                    r[t] = dict(med=float(np.exp(np.median(d['logd'][v].astype(np.float64)))) if v.any() else None, fov=float(d['fov_x']), vf=float(v.mean()),
                                p95=float(np.exp(np.quantile(d['logd'][v].astype(np.float64), .95))) if v.any() else None)
                else:
                    r[t] = 'absent'
            rows.append(r)
        im.close(); [l.close() for l in lab.values()]
    with open(OUT, 'w') as f:
        for r in rows:
            f.write(json.dumps(r)+'\n')
    print('ROWS', len(rows), collections.Counter(r['cls'] for r in rows), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
