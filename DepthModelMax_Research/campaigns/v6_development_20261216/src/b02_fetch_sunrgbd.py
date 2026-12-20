"""Gate B / acquisition 2: SUN RGB-D (non-NYU sensors) by ranged reads of selected members from the 6.89 GB archive.

Excluded: kv1/NYUdata (NYU Depth v2: an EXPOSED benchmark in this project). Sensors kept: Kinect v1 (b3do), Kinect v2, Intel RealSense, Asus Xtion.
Depth: raw `depth/*.png` (holes = 0), decoded as ((d >> 3) | (d << 13)) / 1000 m. Planar z. Group = capture-session proxy (data.sun_group).
Usage: b02_fetch_sunrgbd.py [per_group=3] key=n ...   (n per subset)
"""
import concurrent.futures as cf
import json
import struct
import sys
import time
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
URL = 'https://rgbd.cs.princeton.edu/data/SUNRGBD.zip'
TARGETS = {'kv1/b3dodata': 150, 'kv2/kinect2data': 260, 'kv2/align_kv2': 100, 'realsense/lg': 80, 'realsense/sa': 80, 'realsense/shr': 70,
           'realsense/sh': 10, 'xtion/xtion_align_data': 150}


def read_member(row, retries=4):
    name, off, csize, fsize, ctype = row
    for k in range(retries):
        try:
            req = urllib.request.Request(URL, headers={'Range': f'bytes={off}-{off + 30 + 600 + csize}'})
            b = urllib.request.urlopen(req, timeout=120).read()
            nlen, elen = struct.unpack('<HH', b[26:30])
            data = b[30 + nlen + elen:30 + nlen + elen + csize]
            if len(data) < csize:       # header longer than estimated
                req = urllib.request.Request(URL, headers={'Range': f'bytes={off + 30 + nlen + elen}-{off + 30 + nlen + elen + csize - 1}'})
                data = urllib.request.urlopen(req, timeout=120).read()
                b = b[:0]
            raw = zlib.decompress(data, -15) if ctype == 8 else data
            assert len(raw) == fsize
            return raw, len(b) if len(b) else csize
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(1 + k)


def build(sample, files, out_dir, bucket_name, group):
    import cv2
    import numpy as np
    from depthModelMax.v6 import data as D
    by = {Path(f[0]).parent.name: f for f in files if f[0].startswith(sample + '/')}
    jpg_row = [f for f in files if f[0].startswith(sample + '/image/') and f[0].endswith('.jpg')][0]
    dep_row = [f for f in files if f[0].startswith(sample + '/depth/') and f[0].endswith('.png')][0]
    k_row = [f for f in files if f[0] == sample + '/intrinsics.txt'][0]
    sc_row = [f for f in files if f[0] == sample + '/scene.txt']
    nb = 0
    jpg, n1 = read_member(jpg_row)
    dep, n2 = read_member(dep_row)
    kt, n3 = read_member(k_row)
    nb += n1 + n2 + n3
    scene_type = read_member(sc_row[0])[0].decode().strip() if sc_row else None
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    d16 = cv2.imdecode(np.frombuffer(dep, np.uint8), cv2.IMREAD_UNCHANGED)
    assert d16.shape == img.shape[:2], (d16.shape, img.shape)
    depth = (((d16 >> 3) | (d16 << 13)).astype(np.uint16)).astype(np.float32) / 1000.0
    depth[(d16 == 0) | (depth > 10.0)] = 0                      # holes; Kinect-class sensors are unreliable beyond ~8-10 m
    K = np.array(kt.decode().split(), float)
    h, w = img.shape[:2]
    Kp = (float(K[0]), float(K[4]), float(K[2]) - 1.0, float(K[5]) - 1.0)         # matlab 1-based -> 0-based
    sensor = sample.split('/')[1]
    sid = 'sun_' + sample.split('/', 2)[2].replace('/', '_')[-60:]
    D.save_sample(out_dir, sid, img, depth, jpg_bytes=jpg)
    return {'id': sid, 'dataset': 'sunrgbd', 'camera_id': f'sunrgbd/{sensor}/{round(Kp[0], 1)}', 'sensor': sensor, 'group': group,
            'bucket': bucket_name, 'K': Kp, 'hw': [h, w], 'n_gt_px': int((depth > 0).sum()), 'scene_type': scene_type,
            'depth_median': float(np.median(depth[depth > 0])) if (depth > 0).any() else None, 'source_sample': sample,
            'heldout_camera': False}, nb


def main(argc, *argv):
    from depthModelMax.v6 import campaign as C, data as D
    PER_GROUP = {'kv1/b3dodata': 3, 'kv2/kinect2data': 3}   # coarse-group subsets (few date-hour sessions) allow more samples per group
    rows = json.load(open(C.SCRATCH / 'sunrgbd_index.json'))
    files = rows
    by_sample = defaultdict(list)
    for r in rows:
        p = r[0].split('/')
        if len(p) >= 5:
            by_sample['/'.join(p[:4])].append(r)
    out_dir = C.SCRATCH / 'data' / 'sunrgbd'
    man_path = C.CAMPAIGN / 'manifests' / 'sunrgbd_samples.jsonl'
    done = {json.loads(l)['source_sample'] for l in man_path.read_text().splitlines()} if man_path.exists() else set()
    chosen = []
    stats = {}
    for sub, n in TARGETS.items():
        cands = []
        for s, fs in by_sample.items():
            if '/'.join(s.split('/')[1:3]) != sub:
                continue
            names = {f[0] for f in fs}
            if not any('/image/' in x and x.endswith('.jpg') for x in names) or not any('/depth/' in x and x.endswith('.png') for x in names):
                continue
            if s + '/intrinsics.txt' not in names:
                continue
            g = D.sun_group(s)
            b = D.bucket('sunrgbd', g)
            if b != 'final':
                cands.append((s, g, b))
        cnt, picked = defaultdict(int), []
        for s, g, b in D.stable_pick(cands, lambda x: x[0], len(cands), 'v6-sun-pick'):
            if cnt[g] < PER_GROUP.get(sub, 12) and len(picked) < n:
                picked.append((s, g, b)); cnt[g] += 1
        stats[sub] = {'candidates': len(cands), 'groups_total': len({c[1] for c in cands}), 'picked': len(picked), 'groups_picked': len(cnt)}
        chosen += picked
    C.save_json(C.CAMPAIGN / 'manifests' / 'sunrgbd_selection_stats.json', stats)
    print(json.dumps(stats), 'total', len(chosen), flush=True)
    total, t0 = 0, time.time()
    with cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(build, s, by_sample[s], out_dir, b, g): s for s, g, b in chosen if s not in done}
        for k, f in enumerate(cf.as_completed(futs)):
            try:
                rec, nb = f.result()
            except Exception as e:
                print('FAIL', futs[f], repr(e), flush=True)
                continue
            total += nb
            with open(man_path, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            if k % 100 == 0:
                print(k, f'{total / 1e6:.0f} MB {time.time() - t0:.0f}s', flush=True)
    C.ledger_add({'kind': 'download', 'what': 'SUN RGB-D selected members (image, depth, intrinsics, scene) via HTTP Range', 'source': URL,
                  'actual_bytes': total, 'dest': str(out_dir), 'purpose': 'V6 training/dev/confirm indoor data (4 sensors)',
                  'license': 'SUN RGB-D research use (Song et al. CVPR 2015); NYUdata subset excluded', 'cleanup': 'retain until campaign close'})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
