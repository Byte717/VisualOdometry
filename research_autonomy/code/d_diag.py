"""Block D diagnosis: do the training path and the scoring path agree, on training images and on held-out images?
usage: python d_diag.py <targets dir> <ckpt> <out json> <held-out panel=moge2 results> ..."""
import json
import math
import sys

import cv2
import numpy as np
import torch

import models
from train_scale import Branch, Set


def main(argc, *argv):
    T, ck, out = argv[1:4]; rng = np.random.default_rng(0); items = []
    R = [r for r in map(json.loads, open(f'{T}/index.jsonl')) if r['al'] < .25 and abs(r['e']) < 1]; print('train e by family and view kind', {(f, v): '%d %+.3f |%.3f|' % (len(q), np.mean(q), np.mean(np.abs(q))) for f in sorted({r['family'] for r in R}) for v in (0, 1) for q in [[r['e'] for r in R if r['family'] == f and (r['v'] > 0) == bool(v)]]})
    for f in sorted({r['family'] for r in R}):
        for v in (0, 1):
            q = [r for r in R if r['family'] == f and (r['v'] > 0) == bool(v)]; items += [(f'train {f} ' + ('crops' if v else 'full'), cv2.imread(f"{T}/{q[i]['img']}")[..., ::-1], q[i]['e']) for i in rng.choice(len(q), 120, replace=False)]
    for a in argv[4:]:
        p, res = a.split('='); e = {r['id']: r['e_med'] for r in map(json.loads, open(res)) if r['reg'] == 'U' and 'e_med' in r}; q = [r for r in map(json.loads, open(f'{p}/index.jsonl')) if r['id'] in e]
        items += [('held-out '+p.split('/')[-1], np.load(f"{p}/{q[i]['npz']}")['rgb'], e[q[i]['id']]) for i in rng.choice(len(q), 120, replace=False)]
    m = models.load('moge2').m; b = Branch(m); sh = np.log([w/h for h, w in Set.SH])

    def paths(im):
        h, w = im.shape[:2]; k = min(1, 640/max(h, w)); s = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); H, W = Set.SH[int(np.abs(sh-math.log(w/h)).argmin())]
        o = []
        for x in (cv2.resize(s, (W, H), interpolation=cv2.INTER_AREA), im):
            with torch.inference_mode(), torch.autocast('cuda', torch.float16):
                o.append(float(b(torch.from_numpy(np.ascontiguousarray(x)).cuda().permute(2, 0, 1)[None].float()/255, 1200)))
        return o
    old = np.array([paths(x[1]) for x in items]); b.load_state_dict({k: v.float() for k, v in torch.load(ck, map_location='cuda', weights_only=True).items()}); new = np.array([paths(x[1]) for x in items]); e = np.array([x[2] for x in items]); res = {}
    for n in dict.fromkeys(x[0] for x in items):
        i = np.array([x[0] == n for x in items]); a, c = e[i]+new[i, 0]-old[i, 0], e[i]+new[i, 1]-old[i, 1]
        res[n] = dict(old=np.abs(e[i]).mean(), train_path=np.abs(a).mean(), eval_path=np.abs(c).mean(), bias_old=e[i].mean(), bias_train_path=a.mean(), bias_eval_path=c.mean(), frozen_path_gap=np.abs(old[i, 0]-old[i, 1]).mean(), new_path_gap=np.abs(new[i, 0]-new[i, 1]).mean())
        print(n, {k: round(float(v), 3) for k, v in res[n].items()}, flush=True)
    json.dump(res, open(out, 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
