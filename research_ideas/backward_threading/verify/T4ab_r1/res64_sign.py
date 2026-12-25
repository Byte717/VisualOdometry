"""Review T4ab round 1: is the res64 loop's move z_T - z_1 elementwise non-negative by construction?
ResMLP: h_1 = relu(.) >= 0 and h_k = h_{k-1} + relu(.) >= h_{k-1}; rep feeds z back, add feeds u + z (u >= 0).
Also: the share of the cos_move that two random non-negative vectors would have (baseline for section 4.4).
Usage: res64_sign.py"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun_zs as Z  # noqa: E402

from rerun_zs import C  # noqa: E402


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    rec = Z.recipes()
    for arch in ('res64', 'mlp64'):
        for task in Z.TASKS:
            mins, z1min, cosr = [], [], []
            for s in (0, 1, 2):
                D = C.TASKS[task](s)
                lr, st = rec[(arch, task)]
                net = Z.make(arch, D, s)
                net.load_state_dict(torch.load(os.path.join(Z.ROOT, 'results', 't1_nets', f'{arch}_{task}_s{s}_lr{lr}_st{st}.pt'),
                                               weights_only=True))
                res = arch == 'res64'
                with torch.no_grad():
                    for v in Z.VARS:
                        for (i, j) in Z.PAIRS:
                            u = Z.run_layers(net, 1, i - 1, D['Xte'], res)
                            z = Z.run_layers(net, i, j, u, res)
                            z1 = z
                            for _ in range(7):
                                z = Z.run_layers(net, i, j, z if v == 'rep' else u + 1.0 * z, res)
                            mins.append(float((z - z1).min()))
                            z1min.append(float(z1.min()))
                            # cos between z_1 and a random non-negative vector with the same support statistics:
                            # |xi| (half-normal) masked like a shuffled z_T - z_1
                            mv = (z - z1)
                            perm = torch.randperm(mv.shape[1], generator=torch.Generator().manual_seed(s))
                            r = mv[:, perm]
                            ok = (r.norm(dim=1) > 0) & (z1.norm(dim=1) > 0)
                            cosr.append(float(((r * z1).sum(1)[ok] / (r.norm(dim=1)[ok] * z1.norm(dim=1)[ok])).mean()))
            print(f'{arch} {task}: min over examples/coords of z_8 - z_1: {min(mins):.3g}; min z_1: {min(z1min):.3g}; '
                  f'cos(z_1, move with coordinates shuffled) mean {sum(cosr) / len(cosr):+.3f}')
    print('EXIT res64_sign 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
