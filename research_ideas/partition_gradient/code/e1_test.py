"""Correctness checks for e1_lib (run before the E1 experiments)."""
import numpy as np
import torch
import torch.nn.functional as F

import common as C
import e1_lib as L


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
    return ok


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    ok = True
    D = C.task_planted(7, n_train=600, n_val=300, n_test=300)
    m = C.MLP(D['d_in'], [8, 8], 1, seed=3)
    th = L.model_params(m)
    # (1) bank forward == MLP forward; per-instance gradients == MLP gradients on the same batch
    P = [p.unsqueeze(0).repeat(3, *([1] * p.dim())).clone().requires_grad_(True) for p in th]
    with torch.no_grad():
        for p in P:
            p[1] += 0.01 * torch.randn_like(p[1])
    idx = torch.randint(0, 600, (3, 16))
    g = torch.autograd.grad(L._bce_sum(P, D['Xtr'], D['ytr'], idx), P)
    for i in range(3):
        mm = C.MLP(D['d_in'], [8, 8], 1, seed=3)
        with torch.no_grad():
            for li, Ly in enumerate(mm.layers):
                Ly.weight.copy_(P[2 * li][i])
                Ly.bias.copy_(P[2 * li + 1][i])
        out = mm(D['Xtr'][idx[i]])
        f_ok = torch.allclose(out, L.bank_forward([p[i:i + 1] for p in P], D['Xtr'][idx[i]].unsqueeze(0))[0], atol=1e-5)
        loss = C.loss_fn(out, D['ytr'][idx[i]], 1)
        gm = torch.autograd.grad(loss, [q for Ly in mm.layers for q in (Ly.weight, Ly.bias)])
        g_ok = all(torch.allclose(a, b[i], atol=1e-6) for a, b in zip(gm, g))
        ok &= check(f'forward/grad instance {i}', f_ok and g_ok)
    # (2) engine step == torch SGD(momentum) on the same batch (one instance, shard of one example repeated)
    shards = {'one': [torch.tensor([5])]}
    grp = [{'p': 'one', 'merge': 'none', 'lam': None, 'lr': 0.1, 'masked': False}]
    nodes, _, _ = L.run_engine(th, D['Xtr'], D['ytr'], shards, grp, 1, 4, 3, None, torch.Generator().manual_seed(0))
    mm = C.MLP(D['d_in'], [8, 8], 1, seed=3)
    opt = torch.optim.SGD(mm.parameters(), lr=0.1, momentum=0.9)
    for _ in range(3):
        opt.zero_grad()
        C.loss_fn(mm(D['Xtr'][[5, 5, 5, 5]]), D['ytr'][[5, 5, 5, 5]], 1).backward()
        opt.step()
    ok &= check('engine == torch SGD momentum', all(torch.allclose(a[0, 0], b, atol=1e-5) for a, b in
                                                     zip(nodes, [q for Ly in mm.layers for q in (Ly.weight, Ly.bias)])))
    # (3) merges: fisher with equal F == avg; lam 1/K == avg
    k = 4
    nd = [p.unsqueeze(0).unsqueeze(0).repeat(2, k, *([1] * p.dim())) + 0.1 * torch.randn(2, k, *p.shape) for p in th]
    avg = [p.mean(1) for p in nd]
    fm = L.fisher_merge(nd, [torch.ones_like(p) for p in nd])
    lm = L.lam_merge(nd, th, 1.0 / k)
    ok &= check('fisher(equal F) == avg', all(torch.allclose(a, b, atol=1e-6) for a, b in zip(fm, avg)))
    ok &= check('lam 1/K == avg', all(torch.allclose(a, b, atol=1e-6) for a, b in zip(lm, avg)))
    # (4) softmix with uniform a == avg-merged model; with one-hot a == route; weight mixing != output mixing
    X = D['Xva'][:50]
    uni = torch.full((2, 50, k), 1.0 / k)
    sm = L.route_logits(nd, uni, X, hard=False)
    ref = L.bank_logits(avg, X)
    ok &= check('softmix(uniform) == avg-merge model', torch.allclose(sm, ref, atol=1e-5))
    oh = F.one_hot(torch.randint(0, k, (2, 50)), k).float()
    ok &= check('softmix(one-hot) == route', torch.allclose(L.route_logits(nd, oh, X, hard=False),
                                                             L.route_logits(nd, oh, X, hard=True), atol=1e-5))
    outmix = L.bank_logits([p.reshape(2 * k, *p.shape[2:]) for p in nd], X).view(2, k, -1).mean(1)
    ok &= check('weight mixing differs from output mixing', not torch.allclose(sm, outmix, atol=1e-4),
                f'max diff {float((sm - outmix).abs().max()):.4f}')
    # (5) disjoint training changes only the node's block; frozen output layer
    shards = {'a': [torch.arange(0, 150), torch.arange(150, 300), torch.arange(300, 450), torch.arange(450, 600)]}
    neur = {'a': [np.array([0, 1]), np.array([2, 3]), np.array([4, 5]), np.array([6, 7])]}
    grp = [{'p': 'a', 'merge': 'lam', 'lam': 1.0, 'lr': 0.1, 'masked': True}]
    nodes, merged, _ = L.run_engine(th, D["Xtr"], D["ytr"], shards, grp, k, 16, 20, None,
                                    torch.Generator().manual_seed(0), neur)
    d0 = (nodes[0][0] - th[0]).abs().sum(-1)  # per layer-1 neuron change, per node (k, 8)
    blk_ok = all(float(d0[j][[i for i in range(8) if i not in neur['a'][j]]].sum()) == 0.0 for j in range(k))
    out_ok = all(torch.equal(merged[q][0], th[q]) for q in (3, 4, 5))
    ok &= check('disjoint: node updates only its block; layer-2 bias and output frozen', blk_ok and out_ok)
    # (6) c: identical shard gradients -> c = K-1, c_norm = 1
    Gx = torch.randn(1, 5).repeat(40, 1)
    c, cn = L.alignment_c(Gx, np.arange(40) % k)
    ok &= check('c identical shards', abs(c - (k - 1)) < 1e-6 and abs(cn - 1) < 1e-6, f'c={c:.3f}')
    return 0 if ok else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
