"""V6S2-02c: TUM RGB-D (CC BY 4.0) selective extraction by STREAMING the sequence .tgz (the whole file is read once; bytes counted exactly; nothing stored but kept frames).
Per sequence: keep every 6th rgb and depth frame in memory, pair by timestamp (|dt| < 12 ms), take up to 30 evenly spaced pairs.
Depth: 16-bit PNG, 5000 units per metre, planar z, registered 1:1 to the colour image (OpenNI). fr1/fr2 colour+depth are undistorted with the published colour
distortion (d0..d4); fr3 is published undistorted (d = 0). Intrinsics from the TUM calibration table. Final-bucket sequences are never fetched.
Usage: b06_fetch_tum.py [seqs=comma list of fr1_desk2,...] [byte_cap]"""
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
BASE = 'https://webshare.cvg.cit.tum.de/g/rgbd/dataset'
CAL = {'fr1': ((517.3, 516.5, 318.6, 255.3), (0.2624, -0.9531, -0.0054, 0.0026, 1.1633)),
       'fr2': ((520.9, 521.0, 325.1, 249.7), (0.2312, -0.7849, -0.0033, -0.0001, 0.9172)),
       'fr3': ((535.4, 539.2, 320.1, 247.6), (0.0, 0.0, 0.0, 0.0, 0.0))}
SEQS = {'fr1_desk2': 349445005, 'fr1_360': 417954230, 'fr1_room': 782381450, 'fr1_xyz': 448204271, 'fr2_pioneer_360': 660816325, 'fr2_desk': 1893351095,
        'fr3_cabinet': 507027217, 'fr3_large_cabinet': 497551823, 'fr3_structure_texture_far': 520806553, 'fr3_nostructure_texture_far': 211008272}


class Counting(io.RawIOBase):
    def __init__(self, r, limit):
        self.r, self.n, self.limit = r, 0, limit

    def readable(self):
        return True

    def readinto(self, b):
        d = self.r.read(len(b))
        self.n += len(d)
        if self.n > self.limit:
            raise RuntimeError('byte limit exceeded')
        b[:len(d)] = d
        return len(d)


def main(argc, *argv):
    import cv2
    import numpy as np
    from depthModelMax.v6 import campaign as C, data as D
    o = dict(a.split('=', 1) for a in argv[1:argc])
    seqs = o.get('seqs', ','.join(SEQS)).split(',')
    out_dir = C.SCRATCH / 'data' / 'tum'
    man_path = C.CAMPAIGN / 'manifests' / 'tum_samples.jsonl'
    done = {json.loads(l)['group'] for l in man_path.read_text().splitlines()} if man_path.exists() else set()
    for sq in seqs:
        if sq in done:
            continue
        fr = sq.split('_')[0]
        b = D.bucket('tum', sq)
        assert b != 'final', sq
        folder = {'fr1': 'freiburg1', 'fr2': 'freiburg2', 'fr3': 'freiburg3'}[fr]
        name = f'rgbd_dataset_{folder}_' + sq.split('_', 1)[1]
        url = f'{BASE}/{folder}/{name}.tgz'
        size = SEQS.get(sq) or int(urllib.request.urlopen(urllib.request.Request(url, method='HEAD')).headers['Content-Length'])
        if C.downloaded_total() + size * 1.02 > C.LIMIT_BYTES:
            raise RuntimeError('download budget')
        resp = urllib.request.urlopen(url, timeout=120)
        cnt = Counting(resp, int(size * 1.02))
        keep = {'rgb': {}, 'depth': {}}
        idx = {'rgb': 0, 'depth': 0}
        with tarfile.open(fileobj=io.BufferedReader(cnt, 1 << 20), mode='r|gz') as tf:
            for m in tf:
                parts = m.name.split('/')
                if len(parts) == 3 and parts[1] in keep and parts[2].endswith('.png'):
                    idx[parts[1]] += 1
                    if idx[parts[1]] % 6 == 0:
                        keep[parts[1]][float(parts[2][:-4])] = tf.extractfile(m).read()
        resp.close()
        td = np.array(sorted(keep['depth']))
        pairs = []
        for t in sorted(keep['rgb']):
            j = int(np.argmin(np.abs(td - t)))
            if abs(td[j] - t) < 0.012:
                pairs.append((t, float(td[j])))
        sel = [pairs[int(i)] for i in np.linspace(0, len(pairs) - 1, min(30, len(pairs)))] if pairs else []
        (K, dist) = CAL[fr]
        K = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]], np.float64)
        maps = None
        recs = []
        for t, tdp in sel:
            rgb = cv2.imdecode(np.frombuffer(keep['rgb'][t], np.uint8), cv2.IMREAD_COLOR)
            dep = cv2.imdecode(np.frombuffer(keep['depth'][tdp], np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
            h, w = dep.shape
            if any(dist):
                if maps is None:
                    maps = cv2.initUndistortRectifyMap(K, np.array(dist), None, K, (w, h), cv2.CV_32FC1)
                rgb = cv2.remap(rgb, maps[0], maps[1], cv2.INTER_LINEAR)
                dep = cv2.remap(dep, maps[0], maps[1], cv2.INTER_NEAREST)
            rgb = rgb[:, :, ::-1].copy()
            dep = np.where((dep > 0.1) & (dep < 10.0), dep, 0.0)
            sid = f'tum_{sq}_{t:.3f}'
            D.save_sample(out_dir, sid, rgb, dep)
            valid = dep > 0
            recs.append({'id': sid, 'dataset': 'tum', 'camera_id': f'tum/{fr}/{K[0, 0]:.1f}', 'sensor': 'kinect_v1' if fr != 'fr3' else 'xtion', 'group': sq, 'bucket': b,
                         'K': [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], 'hw': [h, w], 'n_gt_px': int(valid.sum()), 'depth_median': float(np.median(dep[valid])) if valid.any() else None,
                         'heldout_camera': False, 'rgb_ts': t, 'depth_ts': tdp, 'undistorted': bool(any(dist))})
        with open(man_path, 'a') as fh:
            for r in recs:
                fh.write(json.dumps(r) + '\n')
        C.ledger_add({'kind': 'download', 'what': f'TUM RGB-D {name}.tgz (streamed, {len(recs)} pairs kept)', 'source': url, 'actual_bytes': cnt.n, 'expected_bytes': size,
                      'dest': str(out_dir), 'purpose': 'V6S2 new camera units (Kinect v1 fr1/fr2, Xtion fr3)', 'license': 'CC BY 4.0', 'cleanup': 'tgz never stored; retain kept frames'})
        print(sq, b, 'bytes', cnt.n, 'pairs', len(pairs), 'kept', len(recs), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
