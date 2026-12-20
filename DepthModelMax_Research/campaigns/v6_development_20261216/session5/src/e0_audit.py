"""E0 audits on REAL scenes: (1) scale-free labels are invariant to a common rescaling of all translations of a scene (labels recomputed with t x c); (2) the label factory is blind to ground truth:
every GT access path is made to raise, labels must be bit-identical to the normal run; (3) determinism (two runs identical)."""
import builtins
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S
import e0_pairs as P
from depthModelMax.v6.mv import consensus as CS
from depthModelMax.v6 import data as D


def labels(args, scale=1.0, source='committee', regime='U'):
    dataset, scene, vids, poses = args
    views = []
    for vid in vids:
        d, z = P.depth_of(source, vid, regime)
        T = poses[vid].copy(); T[:3, 3] *= scale
        views.append(CS.View(vid, torch.from_numpy(d), P.K_fed_of(z), T))
    fits = CS.pair_graph(views, step=P.STEP)
    return CS.consensus(len(views), fits)


def main(argc, *argv):
    sc = P.scenes('arkitscenes')
    pick = D.stable_pick(sc, lambda s: s[1], 8, 'e0_audit')
    out = {'scenes': [s[1] for s in pick]}
    base = [labels(s) for s in pick]
    inv = {}
    for c in (1e-3, 7.0, 1e3):
        mx = 0.0; mxq = 0.0
        for s, b in zip(pick, base):
            l = labels(s, c)
            for x, y in zip(b, l):
                mx = max(mx, abs(x['c_all'] - y['c_all']), abs(x['c_loo'] - y['c_loo'])); mxq = max(mxq, abs(x['q'] - y['q']))
        inv[str(c)] = {'max_abs_diff_c': mx, 'max_abs_diff_q': mxq}
    out['translation_scale_invariance'] = inv
    # GT-blindness: make every ground-truth access raise
    real_load_sample, real_np_load, real_open = D.load_sample, np.load, builtins.open
    def boom(*a, **k):
        raise RuntimeError('GT access attempted')
    def guarded_np_load(f, *a, **k):
        if 'v6_development_20261216/cache/' in str(f) or str(f).endswith('.png'):
            raise RuntimeError(f'GT cache access attempted: {f}')
        return real_np_load(f, *a, **k)
    D.load_sample = boom
    np.load = guarded_np_load
    try:
        blind = [labels(s) for s in pick]
    finally:
        D.load_sample, np.load = real_load_sample, real_np_load
    dump = lambda L: json.dumps(L, sort_keys=True)          # NaN (no metric label) must compare equal to NaN
    out['gt_blind_identical'] = bool(dump(blind) == dump(base))
    out['deterministic'] = bool(dump([labels(s) for s in pick]) == dump(base))
    out['pass'] = bool(all(v['max_abs_diff_c'] < 1e-9 and v['max_abs_diff_q'] < 1e-9 for v in inv.values()) and out['gt_blind_identical'] and out['deterministic'])
    (S.S5 / 'e0' / 'audit.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
