"""Reviewer check X2 (T3 round 2): RESULT 4.4 says the one-hot bits for K >= 4 "are never on in training, so their
first-layer weights stay at init in every net". For the picked loop (mlp_12, i = 1) the feedback u + G2 relu(G1 z) + c2
is added to the 50-dim INPUT of layer 1 in passes >= 2, so those weight columns can receive gradient.

Own code, no t3_*: frozen constructors, the extrapolation data recipe of t3_extrap (pointer_task(with_K=True, Kmax=8),
K uniform on {1, 2, 3} per example from a generator seeded 70,000 + s, T = K passes per example via K groups), the
final ex-loop recipe (SGD momentum 0.9, lr 0.01, 5,000 steps; read from results/t3_extrap.jsonl) and the plain 5-layer
net at the same recipe. Prints max |W1[:, K>=4 columns] - init| for both, seed 0.

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python extrap_bits.py
"""
import torch
import torch.nn.functional as F

import vrec
from vrec import T, C


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    fr = [r for r in vrec.builder('t3_extrap') if r['stage'] == 'final' and r['arm'] == 'ex-loop']
    o, lr, st = {(r['opt'], r['lr'], r['steps']) for r in fr}.pop()
    print('ex-loop recipe from the records:', o, lr, st)
    assert o == 'sgd'
    s = 0
    P = T.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8)
    cols = list(range(42 + 3, 42 + 8))           # one-hot (K - 1) positions for K = 4..8
    for name in ('loop mlp_12', 'plain d5'):
        base = C.MLP(50, [64] * 5, 6, seed=s)
        m = T.Looped(base, 1, 2, 3, 'mlp', path_init='zero', seed=s) if name.startswith('loop') else base
        W0 = base.layers[0].weight.detach().clone()
        opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
        gen = torch.Generator().manual_seed(70_000 + s)
        for step in range(st):
            Ks = torch.randint(1, 4, (128,), generator=gen)
            X, y = P['make'](128, gen, Ks)
            if name.startswith('loop'):
                out = torch.zeros(128, 6)
                parts = []
                for K in (1, 2, 3):
                    idx = (Ks == K).nonzero().squeeze(1)
                    if len(idx):
                        parts.append((idx, m(X[idx], T=K)))
                out = torch.cat([p for _, p in parts])
                yy = torch.cat([y[idx] for idx, _ in parts])
                loss = F.cross_entropy(out, yy)
            else:
                loss = F.cross_entropy(m(X), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        dW = (base.layers[0].weight.detach() - W0)[:, cols].abs()
        dK = (base.layers[0].weight.detach() - W0)[:, 36:42].abs()
        print(f'{name}: max |W1 - init| on the K >= 4 columns {float(dW.max()):.3e} (mean {float(dW.mean()):.3e}); '
              f'for comparison, on the start-node columns {float(dK.max()):.3e}')
    print('EXIT=0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
