"""Byte-limited, resumable-free download of selected MoGe evaluation archives into the campaign scratch directory."""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

REPO = 'Ruicheng/monocular-geometry-evaluation'
REV = '574610d77c0cc14d911a1ff46ec529ba934c8960'


def main(argc, *argv):
    dest = camp.SCRATCH / 'archives'
    dest.mkdir(parents=True, exist_ok=True)
    info = {x['path']: x for x in json.load(urllib.request.urlopen(
        f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}', timeout=60))}
    for name in argv[1:argc]:
        entry = info[name]
        size, oid = entry['lfs']['size'], entry['lfs']['oid']
        limit = int(size * 1.02)
        out = dest / name
        if out.exists() and out.stat().st_size == size:
            print('exists', name)
            continue
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}'
        h, got, t0 = hashlib.sha256(), 0, time.time()
        with urllib.request.urlopen(url, timeout=120) as r, open(out, 'wb') as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                got += len(b)
                if got > limit:
                    raise RuntimeError(f'{name}: exceeded byte limit {limit}')
                h.update(b)
                f.write(b)
        ok = h.hexdigest() == oid and got == size
        camp.ledger_add({'kind': 'download', 'what': name, 'source': url, 'expected_bytes': size, 'limit_bytes': limit,
                         'actual_bytes': got, 'sha256': h.hexdigest(), 'sha256_expected_lfs_oid': oid, 'sha256_ok': ok,
                         'dest': str(out), 'purpose': 'diagnostic cohort (exposed benchmark; diagnostic only)',
                         'license': 'dataset card has no licence field; underlying NYUv2/KITTI/DIODE/ETH3D licences apply (research use)',
                         'seconds': time.time() - t0, 'cleanup': 'pending'})
        camp.event('download', name=name, bytes=got, ok=ok)
        print(name, got, ok, f'{time.time() - t0:.0f}s', flush=True)
        if not ok:
            return 1
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
