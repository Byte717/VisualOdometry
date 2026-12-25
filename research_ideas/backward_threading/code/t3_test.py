"""Checks for t3_stack.py (stacked training == frozen modules trained one by one).
Run: OMP_NUM_THREADS=1 ~/.venvs/orin/bin/python t3_test.py   (exit 0 = all pass)."""
import copy

import torch
import torch.nn.functional as F

import tcommon as T
from tcommon import C
import t3_stack as S


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print('ok', msg, flush=True)


def build(kind, s, d_in=42, w=16):
    base = C.MLP(d_in, [w] * 5, 6, seed=s)
    if kind == 'plain':
        return base
    v, i, j, TT = kind
    return T.Looped(base, i, j, TT, v, path_init='zero' if v != 'add' else 'zero',
                    alpha0=1.0 if v == 'add' else None, seed=s)


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    P = T.pointer_task(n=6, K=3, n_val=300, n_test=300, seed=0)
    kinds = ['plain', ('rep', 2, 4, 3), ('add', 3, 5, 2), ('lin', 1, 3, 4), ('mlp', 2, 5, 3), ('mlp', 1, 2, 5)]
    # 1. stacked forward == frozen forward at init (random-path variants too)
    for kind in kinds:
        mods = [build(kind, s) for s in range(4)]
        if kind != 'plain' and kind[0] in ('lin', 'mlp'):
            # make the path non-zero so the loop really acts
            for m in mods:
                for p in m.path_parameters():
                    with torch.no_grad():
                        p.add_(0.1 * torch.randn_like(p))
        St = S.StackMLP(mods)
        Xs = [P['Xva'][:64] for _ in range(4)]
        check(St.max_diff(Xs) < 1e-5, f'stacked forward == frozen forward {kind}')
    # 2. training: stacked with mixed optimisers == each net with torch.optim on the same data
    opts = [('adam', 1e-3), ('sgd', 0.03), ('adam', 3e-3), ('sgd', 0.1)]
    for kind in kinds:
        mods = [build(kind, 7) for _ in range(4)]          # same init, different optimisers
        refs = [copy.deepcopy(m) for m in mods]
        gen = torch.Generator().manual_seed(5)
        data = [P['sampler'](32, gen) for _ in range(60)]

        def bf(step):
            X, y = data[step - 1]
            return X.expand(4, *X.shape), y.expand(4, *y.shape)
        S.train_stack(mods, [o for o, _ in opts], [lr for _, lr in opts], bf, 60, {60},
                      lambda *a: None, 6)
        worst = 0.0
        for (o, lr), r, m in zip(opts, refs, mods):
            to = (torch.optim.Adam(r.parameters(), lr=lr) if o == 'adam'
                  else torch.optim.SGD(r.parameters(), lr=lr, momentum=0.9))
            for X, y in data:
                to.zero_grad(set_to_none=True)
                C.loss_fn(r(X), y, 6).backward()
                to.step()
            for pa, pb in zip(r.parameters(), m.parameters()):
                worst = max(worst, float((pa - pb).abs().max()))
        check(worst < 2e-5, f'stacked training == torch.optim per net {kind} (max param diff {worst:.2e})')
    # 3. per-example T (extrapolation) == running each K group with its own T through tcommon.Looped
    Pk = T.pointer_task(n=6, K=1, n_val=10, n_test=10, seed=0, with_K=True, Kmax=8)
    g = torch.Generator().manual_seed(3)
    for v, i, j in (('rep', 2, 4), ('lin', 1, 3), ('mlp', 3, 5), ('add', 2, 3)):
        mods = []
        for s in range(3):
            m = T.Looped(C.MLP(Pk['d_in'], [16] * 5, 6, seed=s), i, j, 4, v, path_init='random', seed=s)
            if v == 'add':
                with torch.no_grad():
                    m.alpha.fill_(0.7)
            mods.append(m)
        St = S.StackMLP(mods)
        Ks = torch.randint(1, 4, (3, 50), generator=g)
        Xs = torch.stack([Pk['make'](50, g, Ks[q])[0] for q in range(3)])
        c = 1
        out = St.forward(Xs, Ks + c)
        worst = 0.0
        for q, m in enumerate(mods):
            for K in (1, 2, 3):
                sel = Ks[q] == K
                if sel.any():
                    ref = m(Xs[q][sel], T=K + c)
                    worst = max(worst, float((out[q][sel] - ref).abs().max()))
        check(worst < 1e-5, f'per-example T == grouped tcommon.Looped ({v} {i},{j}) diff {worst:.1e}')
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
