"""Reviewer E7b round 1: test the RESULT's untested hypothesis that re-quantising int4 factors undoes the
recovery-tuning updates on digits10 (beta 0.05, picked lr 0.01, R = 1000). Tuning seeds 100-102, val only.

For each seed: val of the post-hoc q4 net; val after tuning with re-quantised factors (as the builder evaluates);
val after tuning with the fp64 factors (no re-quantisation); val after tuning with only the biases changed
(factors kept at their starting values); training loss before and after; relative change of the factors.

Run: cd verify/E7b_r1 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python check_q4ft.py
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402
import e7b_lib as E  # noqa: E402
import e7b_posthoc as PH  # noqa: E402


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    out = []
    for arm in ('seed+kfac-dW-q4', 'seed+kfac-dW-q8'):
        res = []
        for s in (100, 101, 102):
            net = PH.Net('digits10', s)
            Ws, info, parts = PH.lowrank_arm(net, arm, 0.05)
            bases, Us, Vs, bits = parts
            model = E.FactorNet(bases, Us, Vs, net.b, bits=bits)
            X, y, n_out = net.D['Xtr'], net.D['ytr'], net.D['n_out']
            with torch.no_grad():
                loss0 = float(C.loss_fn(model(X), y, n_out))
            U0 = [u.detach().clone() for u in model.U]
            C.sgd_steps(model, X, y, n_out, C.Batches(len(X), 64, 2000 + s), 1000, 0.01)
            with torch.no_grad():
                loss1 = float(C.loss_fn(model(X), y, n_out))
            Wq, bq = model.eval_weights()
            va_q = net.evaluate(Wq, bq)[0]
            Wf = [model.weight(i, quant=False).detach() for i in range(len(bases))]
            va_f = net.evaluate(Wf, bq)[0]
            va_b = net.evaluate(Ws, bq)[0]  # post-hoc weights, tuned biases
            va_0 = net.evaluate(Ws)[0]
            rel = max(float((u.detach() - u0).norm() / u0.norm()) for u, u0 in zip(model.U, U0))
            res.append((va_0, va_q, va_f, va_b))
            out.append(f'{arm} seed {s}: val post-hoc {va_0:.4f}; tuned re-quantised {va_q:.4f}; tuned fp factors '
                       f'{va_f:.4f}; post-hoc factors + tuned biases {va_b:.4f}; train loss {loss0:.4f} -> {loss1:.4f}; '
                       f'max relative change of U {rel:.3g}')
        m = np.mean(res, axis=0)
        out.append(f'{arm} mean over 3 seeds: post-hoc {m[0]:.4f}, tuned re-quantised {m[1]:.4f}, tuned fp {m[2]:.4f}, '
                   f'post-hoc factors + tuned biases {m[3]:.4f}')
    txt = '\n'.join(out)
    print(txt)
    with open(os.path.join(HERE, 'check_q4ft_out.txt'), 'w') as f:
        f.write(txt + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
