"""Diagnostic for E3 section 4.2 (not pre-registered): is the poor completeness of the 10-step windowed
val-LCA on planted / global a bookkeeping bug or a property of the training dynamics?

Same training as e3_importance.py (chosen lr, seed's minibatch stream). Over steps [400, 600) it computes
the trapezoid val-LCA with 10-step windows AND with 1-step windows, and compares both with the actual val
loss change over the same steps. If 1-step windows close the gap, the 10-step integral is too coarse
(dynamics), not wrong code. Tuning seed 100 only; val split only; no test reads.
"""
import torch

import common as C
import e3_importance as E3


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e3_importance', [__file__, E3.__file__, C.__file__])
    nets = list(argv[1:]) or ['mlp_planted', 'mlp_global', 'mlp_digits10']
    ch = E3.read_choice()
    for net in nets:
        seed = 100
        D = E3.load_data(net, seed)
        m = E3.build(net, D, seed)
        lr = ch[net]['lr']
        P = [p for p in m.parameters()]
        opt = torch.optim.SGD(P, lr=lr, momentum=0.9)
        batches = C.Batches(len(D['Xtr']), 64, seed)

        def vgrad():
            loss = C.loss_fn(m(D['Xva']), D['yva'], D['n_out'])
            return [g.detach() for g in torch.autograd.grad(loss, P)], float(loss.detach())

        def step():
            b = next(batches)
            opt.zero_grad(set_to_none=True)
            C.loss_fn(m(D['Xtr'][b]), D['ytr'][b], D['n_out']).backward()
            opt.step()

        for _ in range(400):
            step()
        g0, l0 = vgrad()
        s1 = s10 = 0.0
        gA, anchor = g0, [p.detach().clone() for p in P]
        gprev, prev = g0, [p.detach().clone() for p in P]
        for k in range(200):
            step()
            g, _ = vgrad()
            with torch.no_grad():
                s1 += sum(float((0.5 * (a + b) * (p - q)).sum()) for a, b, p, q in zip(gprev, g, P, prev))
                prev = [p.detach().clone() for p in P]
                gprev = g
                if (k + 1) % 10 == 0:
                    s10 += sum(float((0.5 * (a + b) * (p - q)).sum()) for a, b, p, q in zip(gA, g, P, anchor))
                    gA, anchor = g, [p.detach().clone() for p in P]
        _, l1 = vgrad()
        rec.write(kind='lca_check', net=net, seed=seed, lr=lr, steps='400-600', dL_val=l1 - l0,
                  trap_window10=s10, trap_window1=s1)
        print(f'{net} lr {lr}: actual dL_val {l1 - l0:+.4f} | trapezoid 10-step windows {s10:+.4f} | '
              f'1-step windows {s1:+.4f}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
