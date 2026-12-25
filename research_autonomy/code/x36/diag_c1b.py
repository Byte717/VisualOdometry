"""X36, second look at control C1 without the camera. The first idea (rounding to 8 bits) was wrong: unrounded photos change nothing. Second idea, written before this run: the makers' focal estimator, run in bfloat16, moves by a few thousandths with the arithmetic of the machine.
(1) Are the estimator's weights those of the published runs? They used the makers' file depthpro2-fov-ew55zg4kq7.pt; we use apple/DepthPro2-focal. Compared number by number.
(2) The estimator alone on the 179 cut control photos with other arithmetic: the plain attention formula instead of the fast one; float16; float32.
If the idea is right: weights identical, and at least two of the other ways differ from our stage 1 by as much as the published runs do (middle |ln focal| about .002, iBims-1 .003 or more), with no lean to one side.
usage: python diag_c1b.py <list.json> <out.jsonl> <the makers' .pt>"""
import importlib.util
import json
import os
import sys

import torch

S = importlib.util.spec_from_file_location('x36run', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py')); R = importlib.util.module_from_spec(S); S.loader.exec_module(R); X = R.X


def main(argc: int, *argv: str) -> int:
    P = X.Photos(argv[1]); m = R.Giant(); fov = m.m.fov; other = torch.load(argv[3], map_location='cpu', weights_only=True); mine = {k: v.cpu() for k, v in fov.state_dict().items()}
    print('WEIGHTS: names equal', set(other) == set(mine), '; tensors that differ', sum(not torch.equal(mine[k], other[k].to(mine[k].dtype)) for k in mine if k in other), 'of', len(mine), flush=True); del m.m.encoder, m.m.decoder; torch.cuda.empty_cache()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    f = open(argv[2], 'w'); mean, std = (torch.tensor(v, device='cuda').view(3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
    def ask(x, prec): fov.precision = prec; return float(fov.focal_length_px(x[None]))
    for s, v in P.list.items():
        for k in range(0, len(v), 20):
            q = P.L[s]._load_instance(k); p = P.L[s]._process_instance({a: (b.copy() if hasattr(b, 'copy') else b) for a, b in q.items()}); x = (p['image'].float().cuda()-mean)/std; row = dict(set=s, id=v[k][0])
            with torch.inference_mode():
                row['base'] = ask(x, torch.bfloat16); row['f16'] = ask(x, torch.float16); row['f32'] = ask(x, torch.float32)
                with sdpa_kernel(SDPBackend.MATH): row['plain'] = ask(x, torch.bfloat16)
            f.write(json.dumps(row)+'\n'); f.flush()
    print('DONE', flush=True); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
