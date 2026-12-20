"""S5-02: temporal partner frames for the AV2 anchor views (train+dev logs only). Partner = same camera, nearest image to ts_A + delta, delta in {+1.0 s, -1.0 s} chosen by the larger metric ego
displacement (>= 2.0 m required, else no partner). Images stored at 0.5x (INTER_AREA) like the cohort. Resumable; accounted in the ledger.
Also lists camera directories (S3 listing bytes are counted)."""
import json
import re
import sys
import threading
import concurrent.futures as cf
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import s5net
from s5net import C, S5
from depthModelMax.v6.mv import av2

BASE = 'https://s3.amazonaws.com/argoverse/'
OUT = S5 / 'data' / 'av2_pairs'
MIN_DISP = 2.0
DELTAS = (1.0, -1.0)
CAP_BYTES = 650_000_000          # stop fetching partner images beyond this (session cap is 4 GB overall)


def main(argc, *argv):
    import cv2
    logs = json.loads((S5 / 'manifests' / 'av2_logs.json').read_text())
    recs = [json.loads(l) for l in (C.CAMPAIGN / 'manifests' / 'av2_samples.jsonl').read_text().splitlines()]
    recs = [r for r in recs if r['bucket'] in ('train', 'dev')]
    assert all(r['group'] in logs for r in recs)
    L = {l: av2.Log(S5 / 'data' / 'av2_meta', l) for l in logs}
    OUT.mkdir(parents=True, exist_ok=True)
    batch, lock = [], threading.Lock()
    listing = {}
    manifest = []
    used = [0]

    def list_cam(log, cam):
        k = (log, cam)
        if k not in listing:
            prefix = f'datasets/av2/sensor/{logs[log]["split"]}/{log}/sensors/cameras/{cam}/'
            keys, token = [], None
            while True:
                u = f'https://s3.amazonaws.com/argoverse?list-type=2&prefix={prefix}&max-keys=1000' + (f'&continuation-token={token}' if token else '')
                t = s5net.get_bytes(u, f'S3 listing {log[:8]}/{cam}', 'S5 partner-frame lookup', 'CC BY-NC-SA 4.0', expected=200_000, batch=batch).decode()
                keys += re.findall(r'<Key>([^<]+)</Key>', t)
                tr = re.findall(r'<NextContinuationToken>([^<]+)', t)
                token = tr[0] if tr else None
                if not token:
                    break
            listing[k] = np.array(sorted(int(Path(x).stem) for x in keys if x.endswith('.jpg')))
        return listing[k]

    def work(r):
        log, cam = r['group'], r['camera_id'].split('/')[1]
        lg = L[log]
        tsA = r['cam_ts']
        best = max(DELTAS, key=lambda d: lg.ego_displacement(tsA, tsA + int(d * 1e9)))
        disp = lg.ego_displacement(tsA, tsA + int(best * 1e9))
        if disp < MIN_DISP:
            return {'anchor': r['id'], 'partner': None, 'reason': f'ego displacement {disp:.2f} m < {MIN_DISP}'}
        arr = list_cam(log, cam)
        j = int(np.argmin(np.abs(arr - (tsA + int(best * 1e9)))))
        tsB = int(arr[j])
        pid = f'{log[:8]}_{tsB}_{cam}'
        p = OUT / f'{pid}.jpg'
        if not p.exists():
            if used[0] > CAP_BYTES:
                return {'anchor': r['id'], 'partner': None, 'reason': 'partner byte budget reached'}
            b = s5net.get_bytes(BASE + f'datasets/av2/sensor/{logs[log]["split"]}/{log}/sensors/cameras/{cam}/{tsB}.jpg', f'AV2 partner {pid}', 'S5 cross-view partner frame', 'CC BY-NC-SA 4.0', expected=800_000, batch=batch)
            used[0] += len(b)
            img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            h2, w2 = int(round(img.shape[0] * 0.5)), int(round(img.shape[1] * 0.5))
            cv2.imwrite(str(p), cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return {'anchor': r['id'], 'partner': pid, 'partner_ts': tsB, 'anchor_ts': tsA, 'dt_s': (tsB - tsA) / 1e9, 'ego_disp_m': disp, 'log': log, 'camera': cam, 'bucket': r['bucket']}

    with cf.ThreadPoolExecutor(4) as ex:
        for i, res in enumerate(ex.map(work, recs)):
            manifest.append(res)
            if (i + 1) % 200 == 0:
                print(i + 1, len(recs), 'partner bytes', used[0], flush=True)
    s5net.flush_batch(batch, 'AV2 partner frames and camera listings (train/dev anchors)', 'S5 cross-view geometry', 'CC BY-NC-SA 4.0')
    (S5 / 'manifests' / 'av2_pairs.jsonl').write_text('\n'.join(json.dumps(m) for m in manifest) + '\n')
    n = sum(m['partner'] is not None for m in manifest)
    print('anchors', len(manifest), 'with partner', n, 'session bytes', s5net.session_bytes())
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
