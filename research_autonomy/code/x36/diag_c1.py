"""X36: why did control C1 fail without the camera (iBims-1 .0056 > .005)? Only the 179 cut control photos; no whole photo is fed or scored. Cluster, one GPU, a few minutes.
Idea, written before the run: X22's program rounds the loader's cut photo to 8 bits before it is fed; the published runs fed the loader's unrounded picture. The makers' focal estimator may react to that; the depth network much less.
Arms (all U and K): r8 = rounded, as in stage 1; raw = unrounded, as published; r8again = rounded once more (is the run repeatable?); raw32 = unrounded, 32-bit arithmetic instead of bfloat16.
If the idea is right, raw gives the published errors back with every set within .001 for U, and r8 repeats stage 1.
usage: python diag_c1.py <list.json> <out.jsonl>"""
import json
import sys

import numpy as np
import torch

import importlib.util
import os
S = importlib.util.spec_from_file_location('x36run', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py')); R = importlib.util.module_from_spec(S); S.loader.exec_module(R); X = R.X


def main(argc: int, *argv: str) -> int:
    assert R.sha(argv[1]) == R.SHA_LIST; P = X.Photos(argv[1]); m = R.Giant(); mean, std = (torch.tensor(v, device='cuda').view(3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225))); f = open(argv[2], 'w')
    for s, v in P.list.items():
        for k in range(0, len(v), 20):
            q = P.L[s]._load_instance(k); p = P.L[s]._process_instance({a: (b.copy() if hasattr(b, 'copy') else b) for a, b in q.items()}); assert q['filename'] == v[k][0]; w, h = X.SIZE[s]; fx = float(p['intrinsics'][0, 0])*w
            raw = p['image'].float().cuda(); r8 = (raw*255).round().clamp(0, 255)/255; g = np.where(p['depth_mask'].numpy(), p['depth'].numpy(), 0).astype(np.float32); row = dict(set=s, id=v[k][0])
            for name, img, prec in (('r8', r8, torch.bfloat16), ('r8again', r8, torch.bfloat16), ('raw', raw, torch.bfloat16), ('raw32', raw, torch.float32)):
                m.m.precision = m.m.fov.precision = prec; x = (img-mean)/std
                with torch.inference_mode(): inv = m.m.predict_inverse_depth(x[None])[0].float(); fu = float(m.m.fov.focal_length_px(x[None]))
                for c, F in (('U', fu), ('K', fx)): d = torch.nan_to_num(F/(w*inv), nan=0., posinf=R.FAR).clamp_max(R.FAR).cpu().numpy(); row[f'{name} {c}'] = X.score(d, g)['e']
                row[f'{name} f'] = fu
            f.write(json.dumps(row)+'\n'); f.flush()
    print('DONE', flush=True); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
