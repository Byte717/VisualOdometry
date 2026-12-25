"""Reviewer check (T3 round 1): is the stacked CNN training (t3_cnn.StackCNN + t3_stack.MultiOpt) the same
procedure as the reference module trained with torch.optim.SGD, for the LOOPED CNNs too?

The builder's float64 diagnostic (code/t3_cnn_float64_diag.py) covered only the plain CNN, and the builder's
10-step float32 check for a LoopCNN first failed at 7.2e-5 (logs/t3_cnn_check.log) before its tolerance was
raised to 2e-4. Here both procedures run in float64 for 30 steps on the same batches; the max weight gap is
printed per step. Formula errors give gaps far above float64 rounding (1e-12) from the first steps.
Run (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python cnn_f64.py
"""
import copy

import torch
import torch.nn.functional as F

import vrec
from vrec import C
import t3_cnn as TC
import t3_stack as S


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    d = C.task_digits10(0)
    d = {k: (v.double() if torch.is_tensor(v) and v.dtype == torch.float32 else v) for k, v in d.items()}
    cases = [('lin (2,4) T=2 random path', lambda: TC.LoopCNN(TC.CNN(seed=1), 2, 4, 2, 'lin', path_init='random', seed=1)),
             ('add (2,3) T=3 alpha 1', lambda: TC.LoopCNN(TC.CNN(seed=1), 2, 3, 3, 'add', alpha0=1.0)),
             ('rep (2,3) T=2', lambda: TC.LoopCNN(TC.CNN(seed=1), 2, 3, 2, 'rep')),
             ('lin (3,4) T=3 zero path', lambda: TC.LoopCNN(TC.CNN(seed=1), 3, 4, 3, 'lin', path_init='zero', seed=1))]
    worst_all = 0.0
    for name, mk in cases:
        for lr in (0.01, 0.03):
            m = mk().double()
            r = copy.deepcopy(m)
            St = TC.StackCNN([m])
            opt = S.MultiOpt(St.params(), ['sgd'], [lr])
            opt.lr = torch.tensor([lr], dtype=torch.float64)   # exact float64 lr (MultiOpt stores float32)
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
                St.write_back()
                gaps.append(max(float((pa - pb).abs().max()) for pa, pb in zip(m.parameters(), r.parameters())))
            worst_all = max(worst_all, max(gaps[:10]))
            print(f'{name}, lr {lr}: max parameter gap after steps 1..30: ' + ' '.join(f'{x:.0e}' for x in gaps), flush=True)
    print(f'worst gap in the first 10 steps over all cases: {worst_all:.1e}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
