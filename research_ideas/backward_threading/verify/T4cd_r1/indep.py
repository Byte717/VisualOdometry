"""Review T4cd round 1: independent, UNSTACKED reimplementation of T4c and T4d training (one net at a time).

Nothing from the builder's t4cd_* / t3_stack / t3_extrap / t3_pointer code is used. Only the frozen definitions are
imported: tcommon.pointer_task, tcommon.Looped, common.MLP, common.paired_ci (via recompute) and torch.optim.
- T4c: n = 6, input pi + s + one-hot(K - 1) (Kmax 8). Training stream Generator().manual_seed(70000 + s); every step
  Ks ~ randint(1, 4, (128,)), then X, y = make(128, gen, Ks). Each K group of the batch runs tcommon.Looped with its own
  T = K (frozen forward), logits put back in batch order, loss = mean cross-entropy over the 128 examples.
  Val K = 1-3: make(2000, Generator(90000 + 100 s + K), K); test K = 1-8: make(5000, Generator(80000 + 100 s + K), K).
  Net: Looped(common.MLP(50, [64]*5, 6, seed=s), 2, 3, T, v, path_init='zero', alpha0 = 1 for add, seed=s).
- T4d: n = 8, K = 6, no K input; val make(5000, Generator(40000 + s), 6), test make(5000, Generator(50000 + s), 6)
  (= pointer_task's own sets); stream Generator(70000 + s), X, y = make(128, gen, 6) each step.
- Optimiser: torch.optim.SGD(momentum 0.9) or torch.optim.Adam (defaults); constant lr.
Rows: verify/T4cd_r1/indep_<mode>.jsonl. Expect equality with the stacked runs only up to float rounding.

Usage (from this folder):
  indep.py c_final v o lr steps seeds        e.g. c_final lin sgd 0.03 5000 0,1
  indep.py c_s2 v                            all 10 recipes x tuning seeds 100-102 (val only; ckpt 5,000 / 20,000)
  indep.py d_final cfg o lr steps seeds      cfg: rep_23_T6 ... or plain_dN
  indep.py d_s2 cfg                          stage 2 (val only)
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
import tcommon as T  # noqa: E402
from tcommon import C  # noqa: E402

CODE = [os.path.join(V.CODE_DIR, 'tcommon.py'), os.path.join(T.PG_CODE, 'common.py'), os.path.abspath(__file__),
        os.path.join(HERE, 'vrec.py')]
OPTS = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
TUNE = [100, 101, 102]


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def make_c(v, s):
    base = C.MLP(50, [64] * 5, 6, seed=s)
    m = T.Looped(base, 2, 3, 3, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)
    # the SPEC's starting point: zero path for lin / mlp (G2 and its bias), alpha0 = 1 for add
    if v == 'lin':
        assert float(m.Fp.weight.abs().max()) == 0.0
    if v == 'mlp':
        assert float(m.G2.weight.abs().max()) == 0.0 and float(m.G2.bias.abs().max()) == 0.0
    if v == 'add':
        assert float(m.alpha) == 1.0 and m.alpha.requires_grad
    return m


def make_d(cfg, s):
    if cfg.startswith('plain_d'):
        return C.MLP(72, [64] * int(cfg[7:]), 8, seed=s)
    v = cfg.split('_')[0]
    return T.Looped(C.MLP(72, [64] * 5, 8, seed=s), 2, 3, 6, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)


def opt_of(m, o, lr):
    return torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9) if o == 'sgd' else torch.optim.Adam(m.parameters(), lr=lr)


class CData:
    def __init__(self, s):
        self.make = T.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8)['make']
        self.val = {K: self.make(2000, torch.Generator().manual_seed(90000 + 100 * s + K), K) for K in (1, 2, 3)}
        self.test = {K: self.make(5000, torch.Generator().manual_seed(80000 + 100 * s + K), K) for K in range(1, 9)}
        self.gen = torch.Generator().manual_seed(70000 + s)

    def batch(self):
        Ks = torch.randint(1, 4, (128,), generator=self.gen)
        X, y = self.make(128, self.gen, Ks)
        return X, y, Ks


@torch.no_grad()
def acc(m, X, y, TT=None):
    out = m(X) if TT is None else m(X, T=TT)
    if not bool(torch.isfinite(out).all()):
        return None
    return float((out.argmax(-1) == y).float().mean())


def c_eval(m, d, test):
    m.eval()
    row = {f'val_K{K}': acc(m, *d.val[K], K) for K in (1, 2, 3)}
    row['val_count'] = sum(int(round(row[f'val_K{K}'] * 2000)) if row[f'val_K{K}'] is not None else 0 for K in (1, 2, 3))
    if test:
        for K in range(1, 9):
            row[f'test_K{K}'] = acc(m, *d.test[K], K)
        for K in (1, 2, 3):
            row[f'test_K{K}_T{K + 2}'] = acc(m, *d.test[K], K + 2)
    m.train()
    return row


def c_train(rec, v, o, lr, steps, seed, ckpts, test, stage):
    torch.manual_seed(0)
    d = CData(seed)
    m = make_c(v, seed)
    opt = opt_of(m, o, lr)
    bad = False
    t0 = time.time()
    for step in range(1, steps + 1):
        X, y, Ks = d.batch()
        out = torch.empty(128, 6)
        parts = []
        for K in (1, 2, 3):
            idx = (Ks == K).nonzero(as_tuple=True)[0]
            if len(idx):
                parts.append((idx, m(X[idx], T=K)))
        out = torch.zeros(128, 6).index_put((torch.cat([p[0] for p in parts]),), torch.cat([p[1] for p in parts]))
        loss = Fn.cross_entropy(out, y)
        if not bool(torch.isfinite(loss)):
            bad = True
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in ckpts:
            row = dict(item='t4c-indep', stage=stage, variant=v, cfg=f'{v}_23', opt=o, lr=lr, steps=step, seed=seed,
                       diverged=bad, elapsed_s=round(time.time() - t0, 1))
            row.update(c_eval(m, d, test and step == steps))
            if v == 'add':
                row['alpha'] = float(m.alpha)
            rec.write(**row)
    log(f'c {stage} {v} {o} {lr} s{seed} {steps} steps {time.time() - t0:.0f}s')


class DData:
    def __init__(self, s):
        P = T.pointer_task(n=8, K=6, seed=s)
        self.make = P['make']
        self.Xva, self.yva, self.Xte, self.yte = P['Xva'], P['yva'], P['Xte'], P['yte']
        # independent regeneration of the val / test sets (pointer_task draws them with these seeds)
        Xv, yv = self.make(5000, torch.Generator().manual_seed(40000 + s), 6)
        assert torch.equal(Xv, self.Xva) and torch.equal(yv, self.yva)
        self.gen = torch.Generator().manual_seed(70000 + s)

    def batch(self):
        return self.make(128, self.gen, 6)


def d_train(rec, cfg, o, lr, steps, seed, ckpts, test, stage):
    torch.manual_seed(0)
    d = DData(seed)
    m = make_d(cfg, seed)
    opt = opt_of(m, o, lr)
    bad = False
    t0 = time.time()
    for step in range(1, steps + 1):
        X, y = d.batch()
        loss = Fn.cross_entropy(m(X), y)
        if not bool(torch.isfinite(loss)):
            bad = True
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in ckpts:
            m.eval()
            va = acc(m, d.Xva, d.yva)
            row = dict(item='t4d-indep', stage=stage, cfg=cfg, opt=o, lr=lr, steps=step, seed=seed, diverged=bad or va is None,
                       val=va, val_count=int(round(va * 5000)) if va is not None else 0, elapsed_s=round(time.time() - t0, 1))
            if test and step == steps:
                row['test'] = acc(m, d.Xte, d.yte)
            m.train()
            rec.write(**row)
    log(f'd {stage} {cfg} {o} {lr} s{seed} {steps} steps {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    mode = argv[1]
    rec = V.VRec(f'indep_{mode}', CODE)
    if mode == 'c_final':
        v, o, lr, st, seeds = argv[2], argv[3], float(argv[4]), int(argv[5]), [int(x) for x in argv[6].split(',')]
        for s in seeds:
            c_train(rec, v, o, lr, st, s, {st}, True, 'final')
    elif mode == 'c_s2':
        for v in argv[2].split(','):
            for o, lr in OPTS:
                for s in TUNE:
                    c_train(rec, v, o, lr, 20000, s, {5000, 20000}, False, 's2')
    elif mode == 'd_final':
        cfg, o, lr, st, seeds = argv[2], argv[3], float(argv[4]), int(argv[5]), [int(x) for x in argv[6].split(',')]
        for s in seeds:
            d_train(rec, cfg, o, lr, st, s, {st}, True, 'final')
    elif mode == 'd_s2':
        for cfg in argv[2].split(','):
            for o, lr in OPTS:
                for s in TUNE:
                    d_train(rec, cfg, o, lr, 20000, s, {5000, 20000}, False, 's2')
    else:
        raise SystemExit('mode')
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
