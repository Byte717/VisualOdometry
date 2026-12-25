"""Review T4cd round 1: are the layer-1 weight columns of the never-trained K bits (K = 4-8) still at their init in the
builder's saved T4c nets (RESULT 4.6: 'With i = 2 the K-bit columns of layer 1 get no gradient in any variant, so they
stay at their init')? Compares each saved net's layer-1 weights with a fresh common.MLP(50, [64]*5, 6, seed=s).
Also reports how far the trained K-bit columns (K = 1-3) moved, for contrast, and the same for T3's i = 1 check nets.

Usage (from this folder): kcols.py  (stdout; saved as logs/kcols.log)
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
from tcommon import C  # noqa: E402


def main():
    rows = [r for r in V.builder('t4cd_extrap') if r['protocol'] in ('final', 'shared', 'check-t3')]
    kb = 42
    out = {}
    for r in rows:
        sd = torch.load(os.path.join(V.RES, 't4cd_nets', r['net_file']), weights_only=True)
        W = sd['base.layers.0.weight']
        W0 = C.MLP(50, [64] * 5, 6, seed=r['seed']).layers[0].weight.detach()
        unseen = float((W[:, kb + 3:] - W0[:, kb + 3:]).abs().max())
        seen = float((W[:, kb:kb + 3] - W0[:, kb:kb + 3]).abs().max())
        out.setdefault((r['protocol'], r['cfg']), []).append((unseen, seen))
    for k, v in sorted(out.items()):
        print(f'{k}: max |W - W_init| over K = 4-8 columns, worst seed {max(x[0] for x in v):.3g}; '
              f'trained K = 1-3 columns {min(x[1] for x in v):.3g} .. {max(x[1] for x in v):.3g}  ({len(v)} seeds)')


if __name__ == '__main__':
    main()
