"""X38a step 1 (CPU): C1's photos of five families -> NEXTGEN image shards, truth label shards, and a 'home' dev manifest.

usage: python ingest_c1.py --views <C1 view dirs, comma> --sources <panel dirs, comma> --root $NG [--first 900000] [--per 1000] [--home-out home.json] [--workers 8]
  --views    C1's view directories (train_c1.py 'targets' output; index.jsonl rows id, v, family, scene, e, al). They fix the photo list and C1's
             site roles exactly as train_c1.load did: views with al < .25 and |e| < 1; sites of a family ordered by sha256('c1:<family>:<site>'),
             first 10% 'gate', next 6% 'stop', the rest 'train' (train_c1.roles). A frame is used when its full view (v = 0) was kept.
  --sources  panel directories with the original frames (index.jsonl rows id, family, scene, npz; npz rgb uint8, depth in m (0 or nan = none), K in px)
Families kept: ARKitScenes, Argoverse2, Hypersim, TartanAirV2, MetricScenes (photo and video parts). CARLA and PanoInfinigen are left out: ranked dev families.
Writes $NG/images/shard-%06d.tar from --first: train-site photos first, then stop and gate photos in shards of their own from --first + 50000 (teachers label only the first ones);
         keys c1_<family>_<12 hex of sha256(part/id)>; the json adds family, part, place, x38a_role, c1_id, fov_true (SHARD_FORMAT fields otherwise; exif null)
       $NG/x38a/gt/shard-%06d.tar: the truth in the label format (teacher 'gt', cam 'K', own_mask 0), same shard numbers and keys
       $NG/x38a/c1_photos.jsonl, $NG/x38a/c1_shards.json (first and last shard of each role group), and --home-out: a prep_dev.py-style manifest of the
       gate sites ({"x38_dev_manifest": 1, "sets": {"home_<family>[_<j>]": {"panel", "photos": [[id, place]], "role": "report", "family": "home:<family>"}}}).
A shard whose image and truth files both exist is skipped (rerunnable)."""
import argparse
import collections
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x38a_common as xc  # noqa: E402
import shards  # noqa: E402

HOLDOUT_GAP = 50000

LONG = 1024


def c1_roles(view_dirs):
    """{(part family, frame id): (group family, scene, role)} for frames whose full view C1 kept; plus drop counts. train_c1's own functions."""
    import train_c1
    R, drop = [], collections.Counter()
    for d in view_dirs:
        for r in map(json.loads, open(f'{d}/index.jsonl')):
            if r['al'] < .25 and abs(r['e']) < 1:
                R.append(r)
            else:
                drop[r['family']] += 1
    ro = train_c1.roles(R); out = {}
    for r in R:
        g = train_c1.fam(r)[0]
        if r['v'] == 0 and g in xc.KEEP_FAMILIES:
            out[r['family'], r['id']] = (g, r['scene'], ro[g, r['scene']])
    return out, drop


def phash(img):
    """acquire.py's own 64-bit pHash of a PIL image, 16 hex (as acquire.py writes it for the web photos, so the two can be compared; review B F11)"""
    from acquire import phash as p
    return f'{p(img):016x}'


def one(job):
    """-> (key, meta, jpg bytes, truth label bytes) or (key, None, reason, None)"""
    key, part, fid, place, family, role, src_dir, npz = job
    try:
        z = np.load(f'{src_dir}/{npz}'); rgb, d, K = z['rgb'], z['depth'].astype(np.float32), z['K']
        h0, w0 = rgb.shape[:2]; k = LONG/max(h0, w0); im = Image.fromarray(rgb)
        if k < 1:
            im = im.resize((max(1, round(w0*k)), max(1, round(h0*k))), Image.BOX)
        w, h = im.size; buf = io.BytesIO(); im.save(buf, 'JPEG', quality=95); jpg = buf.getvalue()
        v = np.isfinite(d) & (d > 0)
        if v.sum() < 100:
            return key, None, 'fewer than 100 true pixels', None
        L, V = shards.resize_log_depth(np.log(np.where(v, d, 1)), v, shards.label_size(h, w))
        if not V.any():
            return key, None, 'no true pixel at the label size', None
        fov = xc.fov_from_K(K, w0)
        gt = xc.encode_label(logd=L, valid=V, own_mask=0, fov_x=fov, teacher='gt', cam='K', tokens=-1, w=w, h=h)
        meta = dict(key=key, source='c1', licence=xc.LICENCE[family], url=None, w0=w0, h0=h0, w=w, h=h, exif=None, fov_x_exif=None, phash=phash(im),
                    split='train' if role == 'train' else 'dev_holdout', family=family, part=part, place=place, x38a_role=role, c1_id=fid, fov_true=fov)
        return key, meta, jpg, gt
    except Exception as e:
        return key, None, f'{type(e).__name__}: {e}', None


def main(argc: int, *argv: str) -> int:
    p = argparse.ArgumentParser(prog='ingest_c1.py'); p.add_argument('--views', required=True); p.add_argument('--sources', required=True); p.add_argument('--root', required=True)
    p.add_argument('--first', type=int, default=900000); p.add_argument('--per', type=int, default=1000); p.add_argument('--home-out'); p.add_argument('--workers', type=int, default=8)
    a = p.parse_args(list(argv[1:])); roles, drop = c1_roles(a.views.split(',')); src = {}
    for d in a.sources.split(','):
        for r in map(json.loads, open(f'{d}/index.jsonl')):
            src.setdefault((r['family'], r['id']), (d, r['npz']))
    miss = [k for k in roles if k not in src]; jobs = []
    print(f'C1 views dropped by C1\'s rule (al >= .25 or |e| >= 1): {dict(drop)}; full frames kept in the five families: {len(roles)}; without a source frame: {len(miss)} {miss[:3]}', flush=True)
    if len(miss) > .01*max(len(roles), 1):
        print('STOP: more than 1% of the frames have no source npz; check --sources', flush=True); return 2
    for (part, fid), (g, scene, role) in roles.items():
        if (part, fid) in src:
            key = f'c1_{g}_{hashlib.sha256(f"{part}/{fid}".encode()).hexdigest()[:12]}'; jobs.append((key, part, fid, scene, g, role, *src[part, fid]))
    order = {'train': 0, 'stop': 1, 'gate': 1}; jobs.sort(key=lambda j: (order[j[5]], j[0])); groups = collections.OrderedDict()
    for j in jobs:
        groups.setdefault(order[j[5]], []).append(j)
    plan, i = [], a.first
    for gi, J in groups.items():
        i = max(i, a.first+HOLDOUT_GAP*gi)          # stop+gate shards from first+50000: a label or base range that overshoots the train shards finds nothing there
        for s in range(0, len(J), a.per):
            plan.append((i, J[s:s+a.per])); i += 1
    os.makedirs(f'{a.root}/x38a/gt', exist_ok=True); rows, fails, n_new = [], [], 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, J in plan:
            ip, gp = shards.image_shard(a.root, i), f'{a.root}/x38a/gt/shard-{i:06d}.tar'
            if os.path.exists(ip) and os.path.exists(gp):
                rows += [json.loads(shards.ImageShard(ip).read(f'{k}.json')) | dict(shard=i) for k in shards.ImageShard(ip).keys()]; continue
            out = list(pool.map(one, J, chunksize=8)); ok = [o for o in out if o[1] is not None]; fails += [(o[0], o[2]) for o in out if o[1] is None]
            shards.write_image_shard(ip, [(k, m, jpg) for k, m, jpg, _ in ok])
            with shards.ShardWriter(gp) as w:
                for k, _, _, gt in ok:
                    w.add(f'{k}.npz', gt)
            rows += [m | dict(shard=i) for _, m, _, _ in ok]; n_new += 1
            print(f'shard {i:06d}: {len(ok)} photos, {len(out)-len(ok)} failed', flush=True)
    xc.write_atomic(f'{a.root}/x38a/c1_photos.jsonl', ''.join(json.dumps(r, sort_keys=True)+'\n' for r in rows))
    spans = {g: [s for s, J in plan if order[J[0][5]] == g] for g in groups}
    xc.write_atomic(f'{a.root}/x38a/c1_shards.json', json.dumps(dict(train=[min(spans[0]), max(spans[0])] if 0 in spans else None, holdout=[min(spans[1]), max(spans[1])] if 1 in spans else None,
                                                                   failures=fails, counts=collections.Counter(f"{r['family']}/{r['x38a_role']}" for r in rows)), indent=1))
    if a.home_out:
        S = collections.OrderedDict()
        for j in jobs:
            if j[5] == 'gate':
                S.setdefault((j[4], j[6]), []).append([j[2], j[3]])
        fams = collections.Counter(f for f, _ in S); sets, seen = {}, collections.Counter()
        for (f, d), ph in S.items():
            seen[f] += 1; sets[f'home_{f}' if fams[f] == 1 else f'home_{f}_{seen[f]}'] = dict(panel=d, photos=ph, role='report', family=f'home:{f}')
        xc.write_atomic(a.home_out, json.dumps(dict(x38_dev_manifest=1, x38a='C1 gate sites of the five training families (reported, never ranked)', sets=sets), indent=1))
    print(f'DONE: {len(rows)} photos in {len(plan)} shards ({n_new} written now), {len(fails)} failed; shards {json.load(open(f"{a.root}/x38a/c1_shards.json"))["train"]} train, '
          f'{json.load(open(f"{a.root}/x38a/c1_shards.json"))["holdout"]} stop+gate', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
