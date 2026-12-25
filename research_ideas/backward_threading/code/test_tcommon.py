"""Checks for tcommon.py. Run: ~/.venvs/orin/bin/python test_tcommon.py (exit 0 = all pass)."""
import torch
import torch.nn.functional as F

import tcommon as T
from tcommon import C


def nets():
    torch.manual_seed(0)
    yield 'mlp', C.MLP(20, [16] * 5, 1, seed=3)
    yield 'res', T.ResMLP(20, 16, 5, 1, seed=3)
    yield 'mlp10', C.MLP(20, [16] * 5, 10, seed=4)


def close(a, b, tol=1e-6):
    return float((a - b).abs().max()) <= tol


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print('ok', msg)


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    x = torch.randn(64, 20)
    for name, base in nets():
        y0 = base(x)
        # 1. T = 1 is the base, for every variant and pair
        for (i, j) in [(1, 2), (2, 3), (2, 5), (4, 5)]:
            for v in ('rep', 'add', 'lin', 'mlp'):
                if v in ('rep', 'add') and i == 1:
                    continue
                for init in ('zero', 'random'):
                    m = T.Looped(base, i, j, 1, v, path_init=init)
                    check(close(m(x), y0), f'{name} T=1 equals base ({v}, {init}, {i},{j})')
        # 2. zero-initialised paths are function-preserving at any T
        for (i, j) in [(1, 3), (2, 4), (3, 5)]:
            for v in ('add', 'lin', 'mlp'):
                if v == 'add' and i == 1:
                    continue
                m = T.Looped(base, i, j, 4, v, path_init='zero')
                check(close(m(x), y0), f'{name} zero path preserves function at T=4 ({v}, {i},{j})')
        # 3. rep T=2 by hand: layers 1..i-1, then i..j twice, then the rest
        i, j = 2, 4
        hs = T.plain_forward_hidden(base, x)
        z = hs[j - 1]
        for k in range(i, j + 1):
            z = T.phi(base, k, z)
        for k in range(j + 1, T.n_hidden(base) + 1):
            z = T.phi(base, k, z)
        o = base.layers[-1](z)
        o = o.squeeze(-1) if o.shape[-1] == 1 else o
        check(close(T.Looped(base, i, j, 2, 'rep')(x), o), f'{name} rep T=2 matches hand computation')
        # 4. add with alpha = 1 at T=2: layer i sees h_{i-1} + h_j
        m = T.Looped(base, 2, 3, 2, 'add', alpha0=1.0)
        hs = T.plain_forward_hidden(base, x)
        z = hs[0] + hs[2]
        for k in range(2, 4):
            z = T.phi(base, k, z)
        for k in range(4, 6):
            z = T.phi(base, k, z)
        o = base.layers[-1](z)
        o = o.squeeze(-1) if o.shape[-1] == 1 else o
        check(close(m(x), o), f'{name} add alpha=1 T=2 matches hand computation')
        # 5. MACs
        n_out = base.layers[-1].out_features
        plain = 20 * 16 + 4 * 16 * 16 + 16 * n_out
        check(T.plain_macs(base) == plain, f'{name} plain MACs')
        m = T.Looped(base, 2, 4, 3, 'mlp')
        check(m.macs() == plain + 2 * (3 * 16 * 16) + 2 * (2 * 16 * 16), f'{name} looped MACs (mlp, T=3)')
        check(T.Looped(base, 2, 4, 1, 'mlp').macs() == plain, f'{name} T=1 MACs = plain')
        # 6. deepen is function-preserving and has the right depth
        d = T.deepen(base, 3, 4)
        check(close(d(x), y0, 1e-5) and len(d.layers) == len(base.layers) + 4, f'{name} deepen')
        # 7. gradients reach a zero-initialised path
        m = T.Looped(base, 2, 5, 3, 'lin')
        C.loss_fn(m(x), (torch.rand(64) > 0.5).long() if n_out == 1 else torch.randint(0, 10, (64,)),
                  n_out).backward()
        check(float(m.Fp.weight.grad.abs().sum()) > 0, f'{name} zero path receives gradient')
        base.zero_grad()
        # 8. adapter is function-preserving with zero init
        a = T.Adapted(base, 3, 'mlp')
        check(close(a(x), y0), f'{name} adapter zero init preserves function')
        check(sum(p.numel() for p in a.path_parameters())
              == sum(p.numel() for p in T.Looped(base, 2, 3, 2, 'mlp').path_parameters()),
              f'{name} adapter has the looped path parameter count (i >= 2)')
    # 9. pointer chasing labels by hand
    P = T.pointer_task(n=4, K=2, n_val=50, n_test=50, seed=0)
    X, y = P['Xva'], P['yva']
    pi = X[:, :16].reshape(-1, 4, 4).argmax(-1)
    s = X[:, 16:20].argmax(-1)
    ref = pi[torch.arange(len(s)), pi[torch.arange(len(s)), s]]
    check(bool((ref == y).all()), 'pointer K=2 labels')
    check(bool((pi != torch.arange(4)).all()), 'pointer has no self-loops')
    g = torch.Generator().manual_seed(1)
    Ks = torch.tensor([1, 2, 3, 1])
    Pk = T.pointer_task(n=4, K=1, n_val=10, n_test=10, seed=0, with_K=True, Kmax=8)
    Xb, yb = Pk['sampler'](4, g, Ks)
    pi = Xb[:, :16].reshape(-1, 4, 4).argmax(-1)
    cur = Xb[:, 16:20].argmax(-1)
    for step in range(3):
        nxt = pi[torch.arange(4), cur]
        cur = torch.where(step < Ks, nxt, cur)
    check(bool((cur == yb).all()) and bool((Xb[:, 20:].argmax(-1) == Ks - 1).all()), 'pointer variable K')
    R = T.task_randlabel(0, N=100)
    check(R['Xtr'].shape == (100, 20), 'randlabel shapes')
    print('ALL PASS')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
