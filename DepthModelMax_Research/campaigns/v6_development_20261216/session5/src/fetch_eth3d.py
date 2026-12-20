"""S5-03: ETH3D high-res multi-view TRAINING scenes (distorted JPG + calibration, GT depth maps). Usage: fetch_eth3d.py scene [scene ...]
Verifies Content-Length against the HEAD size before download; extracts with bsdtar into session5/data/eth3d; archives kept until cleanup."""
import subprocess
import sys
import urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import s5net
from s5net import S5

LIC = 'ETH3D (no explicit licence text found on eth3d.net; anonymous public download links; research use; cite Schops et al. CVPR 2017)'


def size(url):
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
        return int(r.headers['Content-Length'])


def main(argc, *argv):
    from depthModelMax.v6 import data as D
    for scene in argv[1:argc]:
        if D.bucket('eth3d', scene) not in ('train', 'dev'):
            raise PermissionError(f'{scene}: locked partition {D.bucket("eth3d", scene)}')
        for kind in ('jpg', 'depth'):
            n = f'{scene}_dslr_{kind}'
            url = f'https://www.eth3d.net/data/{n}.7z'
            sz = size(url)
            e = s5net.get_file(url, S5 / 'data' / 'eth3d_archives' / f'{n}.7z', sz, f'S5 ETH3D {scene} ({kind})', LIC)
            print(n, sz, 'downloaded' if e else 'present', 'session bytes', s5net.session_bytes(), flush=True)
            subprocess.run(['tar', '-xf', str(S5 / 'data' / 'eth3d_archives' / f'{n}.7z'), '-C', str(S5 / 'data' / 'eth3d')], check=True)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
