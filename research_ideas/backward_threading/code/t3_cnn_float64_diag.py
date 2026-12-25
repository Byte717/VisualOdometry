"""Diagnostic for RESULT_T3 section 2.4: why stacked CNN training and torch.optim.SGD drift apart.

Trains one CNN in float64 two ways (StackCNN + MultiOpt, and the nn.Conv2d module + torch.optim.SGD) on
the same batches and prints the max weight gap after every step. A smooth slow growth followed by a jump
in a single step points to a ReLU kink flip caused by rounding, not to a formula error.
Run (from code/): OMP_NUM_THREADS=1 ~/.venvs/orin/bin/python t3_cnn_float64_diag.py
"""
import copy

import torch
import torch.nn.functional as F

import t3_cnn as TC
import t3_stack as S
from tcommon import C


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    d = C.task_digits10(0)
    d = {k: (v.double() if torch.is_tensor(v) and v.dtype == torch.float32 else v) for k, v in d.items()}
    for lr in (0.01, 0.05):
        m = TC.CNN(seed=1).double()
        r = copy.deepcopy(m)
        St = TC.StackCNN([m])
        opt = S.MultiOpt(St.params(), ['sgd'], [lr])
        ropt = torch.optim.SGD(r.parameters(), lr=lr, momentum=0.9)
        bt = C.Batches(len(d['Xtr']), 64, 7)
        gaps = []
        for _ in range(30):
            b = next(bt)
            St.zero_grad()
            F.cross_entropy(St.forward(d['Xtr'][b][None])[0], d['ytr'][b]).backward()
            opt.step()
            ropt.zero_grad()
            F.cross_entropy(r(d['Xtr'][b]), d['ytr'][b]).backward()
            ropt.step()
            with torch.no_grad():
                gaps.append(max(float((St.W[k][0] - r.layers[k].weight.permute(2, 3, 1, 0)
                                       .reshape(-1, r.layers[k].out_channels)).abs().max()) for k in range(4)))
        print('lr', lr, 'max weight gap per step:', ' '.join(f'{x:.0e}' for x in gaps), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
