"""S5: undistort ETH3D DSLR images + GT depth to ideal pinhole views (776 px wide, centre-convention K) and store them like the cohort (jpg + uint16 png depth, 1/256 m units),
with a manifest of K, T_wc (metres), scene identity. Usage: build_eth3d_views.py scene [scene ...]"""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from depthModelMax.v6 import campaign as C, data as D
from depthModelMax.v6.mv import eth3d as E

S5 = C.CAMPAIGN / 'session5'
ROOT = S5 / 'data' / 'eth3d'
OUT = S5 / 'data' / 'eth3d_views'


def main(argc, *argv):
    man = S5 / 'manifests' / 'eth3d_views.jsonl'
    have = {json.loads(l)['id'] for l in man.read_text().splitlines()} if man.exists() else set()
    for scene in argv[1:argc]:
        if D.bucket('eth3d', scene) not in ('train', 'dev'):
            raise PermissionError(f'{scene}: locked partition')
        S = E.Scene(ROOT, scene)
        for n in S.names:
            vid = f'eth3d_{scene}_{Path(n).stem}'
            if vid in have:
                continue
            v = S.view(n, out_w=776, depth_convention='z', ss=4, min_frac=0.1)
            D.save_sample(OUT / scene, vid, v['rgb'], v['depth'])
            rec = {'id': vid, 'dataset': 'eth3d', 'scene': scene, 'image': n, 'K': list(map(float, v['K'])), 'hw': list(v['hw']), 'T_wc': v['T_wc'].tolist(),
                   'n_gt_px': int((v['depth'] > 0).sum()), 'depth_median': float(np.median(v['depth'][v['depth'] > 0])) if (v['depth'] > 0).any() else None,
                   'camera': {'model': 'THIN_PRISM_FISHEYE->PINHOLE(undistorted, 776 px wide)', 'f_px_at_776': v['K'][0]}}
            with open(man, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        print(scene, len(S.names), 'views', flush=True)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
