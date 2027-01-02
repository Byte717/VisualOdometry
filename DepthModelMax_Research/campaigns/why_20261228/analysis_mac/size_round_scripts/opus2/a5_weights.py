"""How far did 8,000 steps move the encoder?  The pretrained weights are not on this Mac, but every run started from the same ones,
so for two runs a, b: |a - b| <= |a - start| + |b - start|, and the mean over runs is the best guess of start + shared movement.
Reported per block: |a - b| / |a| for our seeds, for ours against the copy, and the mask token (never trained) as a check."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'field/runs'
NAMES = {'s0': 'detail12_moge5_blur_all__long', 's1': 'detail12_moge5_blur_all_s1__long', 's2': 'detail12_moge5_blur_all_s2__long',
         't0': 'detail12_moge5_blur_all_still__long', 'c0': 'moge_s_blur_all__long', 'c1': 'moge_s_blur_all_s1__long'}


def encoder(name):
    state = torch.load(RUNS / NAMES[name] / 'last.pt', map_location='cpu', weights_only=True)['model']
    for prefix in ('encoder.backbone.', 'model.encoder.backbone.'):
        found = {k[len(prefix):]: v.float() for k, v in state.items() if k.startswith(prefix)}
        if found:
            return found
    raise SystemExit('no encoder in ' + name)


def main(argc, *argv):
    e = {n: encoder(n) for n in NAMES}
    keys = [k for k in e['s0'] if e['s0'][k].is_floating_point() and k in e['c0'] and e['s0'][k].shape == e['c0'][k].shape]
    groups = {}
    for k in keys:
        g = k.split('.')[1].zfill(2) if k.startswith('blocks.') else k
        groups.setdefault(g, []).append(k)
    flat = {n: {g: torch.cat([e[n][k].flatten() for k in ks]) for g, ks in groups.items()} for n in e}
    pairs = (('s0', 's1'), ('s0', 's2'), ('s0', 't0'), ('s0', 'c0'), ('c0', 'c1'))
    print('%-28s %8s ' % ('block', 'rms'), ' '.join('%7s' % ('-'.join(p)) for p in pairs))
    for g in sorted(groups):
        w = flat['s0'][g]
        print('%-28s %8.4f ' % (g, w.pow(2).mean().sqrt()), ' '.join('%6.2f%%' % (100 * (flat[a][g] - flat[b][g]).norm() / w.norm()) for a, b in pairs))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
