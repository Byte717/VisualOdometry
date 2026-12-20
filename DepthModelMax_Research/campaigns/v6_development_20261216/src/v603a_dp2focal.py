"""V603a: Depth Pro 2 independent focal estimator (apple/DepthPro2-focal, 23.5M) on every cached view -> manifests/dp2focal.jsonl.

Views are rebuilt exactly as in v602_cache.py (same crop RNG seeds). Output: log focal in MoGe convention of the fed grid, plus pixel focal.
Usage: v603a_dp2focal.py [limit=N]
"""
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argc, *argv):
    import numpy as np
    import torch
    from depthModelMax.v6 import cache, campaign as C, data as D, foundations as FD
    from depthModelMax.v5 import backend, diagnostics as dg
    from v602_cache import CROP_FRACS
    opts = dict(a.split('=', 1) for a in argv[1:argc])
    device = backend.select_device('mps')
    FD.setup_sources()
    for extra in (C.SCRATCH / 'pylibs', C.SCRATCH / 'src' / 'ml-depth-pro-2' / 'src'):
        sys.path.insert(0, str(extra))
    from safetensors.torch import load_file
    from depth_pro_2.network.fov import FOVEstimator
    fov = FOVEstimator(torch.float32)
    fov.load_state_dict(load_file(C.SCRATCH / 'weights' / 'DepthPro2-focal.safetensors'), strict=True)
    fov = fov.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    out_path = C.CAMPAIGN / 'manifests' / 'dp2focal.jsonl'
    done = {json.loads(l)['view_id'] for l in out_path.read_text().splitlines()} if out_path.exists() else set()
    recs = sorted(D.manifest(), key=lambda r: r['id'])
    t0, n = time.time(), 0
    with open(out_path, 'a') as fh:
        for r in recs[:int(opts.get('limit', 10 ** 9))]:
            views = [(r['id'], None)] + [(f"{r['id']}__crop{k}", fr) for k, fr in enumerate(CROP_FRACS[r['dataset']][r['bucket']])]
            views = [v for v in views if v[0] not in done]
            if not views:
                continue
            rgb, depth = D.load_sample(D.sample_dir(r), r['id'])
            for vid, frac in views:
                if frac is None:
                    rgb_v, depth_v, K_v = rgb, depth, tuple(r['K'])
                else:
                    rng = np.random.default_rng(int(hashlib.sha256(vid.encode()).hexdigest()[:8], 16))
                    rgb_v, depth_v, K_v, _ = D.crop_view(rgb, depth, tuple(r['K']), frac, rng)
                img, Kf = cache.feed(rgb_v, depth_v, K_v)
                x = ((img.to(device) - mean) / std)[None]
                with torch.inference_mode():
                    fpx = float(fov.focal_length_px(x))
                fh.write(json.dumps({'view_id': vid, 'f_px': fpx, 'log_focal_moge': float(np.log(dg.focal_from_fx(fpx, *img.shape[-2:]))),
                                     'log_focal_true_moge': float(np.log(D.moge_focal(Kf, *img.shape[-2:])))}) + '\n')
                n += 1
            fh.flush()
            if n % 200 < 3:
                print(n, f'{time.time() - t0:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
