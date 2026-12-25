"""Reviewer T5 round 1: independent UNSTACKED reimplementation of SPEC_T5 (my own code; only the frozen test bed
is shared: tcommon.pointer_task / Looped / phi and common.MLP). No t3_stack, no t5_run, no t3_extrap code.

- training stream (as SPEC_T4 T4c): gen = Generator().manual_seed(70000 + s); per step Ks ~ U{1,2,3} (128 values)
  then X, y = make(128, gen, Ks); batch 128;
- randT: egen = Generator().manual_seed(71000 + s); per step e ~ U{0..4} (128 values); every example runs K + e
  passes (batch split into groups of equal K + e, each group through the frozen Looped forward with its own T);
  loss = mean over the 128 examples of the cross-entropy after the last pass;
- multiT: batch split by K; each group runs K + 4 passes of the frozen forward with trace; read-outs = layers
  4, 5 and the output layer applied to z after passes K, K + 1, ..., K + 4; loss = mean over examples of the mean
  over the 5 read-outs of the cross-entropy;
- net: common.MLP(50, [64]*5, 6, seed=s) in tcommon.Looped(base, 2, 3, 3, v, path_init='zero',
  alpha0 = 1 for add, seed=s); optimiser torch.optim.SGD(momentum 0.9) or torch.optim.Adam (defaults), constant lr;
- test: make(5000, Generator().manual_seed(80000 + 100 s + K), K), K = 1..8, frozen forward at T = K-1..K+4;
  val K = 1..3: make(2000, Generator().manual_seed(90000 + 100 s + K), K) at T = K.
Usage (from verify/T5_r1/): indep.py <scheme> <variant> <seeds comma> [--opt sgd --lr 0.01 --steps 20000]
Rows: indep.jsonl (one 'run' row per (scheme, variant, recipe, seed) with all acc(K, T)).
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import vrec as V
import tcommon as T
from tcommon import C

HERE = V.HERE
CODE = [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py'), os.path.join(V.CODE_DIR, 'tcommon.py')]
PICKS = {'add': ('sgd', 0.01, 20000), 'lin': ('sgd', 0.03, 5000), 'mlp': ('sgd', 0.01, 5000)}
N, KMAX, B, W, L = 6, 8, 128, 64, 5
I, J = 2, 3


def task():
    return T.pointer_task(n=N, K=1, seed=0, with_K=True, Kmax=KMAX)['make']


def build(v, s):
    base = C.MLP(N * N + N + KMAX, [W] * L, N, seed=s)
    return T.Looped(base, I, J, 3, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)


def readout(m, z):
    h = z
    for k in range(J + 1, L + 1):
        h = T.phi(m.base, k, h)
    return m.base.layers[-1](h)


def loss_randT(m, X, y, Tex):
    ce = torch.zeros(len(y))
    for t in torch.unique(Tex).tolist():
        idx = (Tex == t).nonzero(as_tuple=True)[0]
        out = m(X[idx], T=int(t))
        ce = ce.index_put((idx,), F.cross_entropy(out, y[idx], reduction='none'))
    return ce.mean()


def loss_multiT(m, X, y, Ks):
    ce = torch.zeros(len(y))
    for K in torch.unique(Ks).tolist():
        idx = (Ks == K).nonzero(as_tuple=True)[0]
        _, zs = m(X[idx], T=K + 4, trace=True)
        per = torch.stack([F.cross_entropy(readout(m, zs[K + o - 1]), y[idx], reduction='none') for o in range(5)])
        ce = ce.index_put((idx,), per.mean(0))
    return ce.mean()


@torch.no_grad()
def acc_at(m, X, y, TT):
    return float((m(X, T=TT).argmax(-1) == y).float().mean())


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('scheme', choices=['multiT', 'randT', 'T4c'])
    ap.add_argument('variant', choices=['add', 'lin', 'mlp'])
    ap.add_argument('seeds')
    ap.add_argument('--opt')
    ap.add_argument('--lr', type=float)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--rec', default='indep')
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    make = task()
    rec = V.VRec(a.rec, CODE)
    o, lr, st = PICKS[a.variant]
    o = a.opt or o
    lr = a.lr if a.lr is not None else lr
    st = a.steps or st
    for s in [int(x) for x in a.seeds.split(',')]:
        m = build(a.variant, s)
        m.train()
        params = list(m.parameters())
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9) if o == 'sgd' else torch.optim.Adam(params, lr=lr)
        gen = torch.Generator().manual_seed(70_000 + s)
        egen = torch.Generator().manual_seed(71_000 + s)
        t0 = time.time()
        bad = False
        e_counts = np.zeros(5, dtype=int)
        for step in range(1, st + 1):
            Ks = torch.randint(1, 4, (B,), generator=gen)
            X, y = make(B, gen, Ks)
            if a.scheme == 'randT':
                e = torch.randint(0, 5, (B,), generator=egen)
                e_counts += np.bincount(e.numpy(), minlength=5)
                loss = loss_randT(m, X, y, Ks + e)
            elif a.scheme == 'multiT':
                loss = loss_multiT(m, X, y, Ks)
            else:
                loss = loss_randT(m, X, y, Ks)          # T4c: T = K, loss at the last pass
            if not torch.isfinite(loss):
                bad = True
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 5000 == 0:
                print(f'{time.strftime("%H:%M:%S")} {a.scheme} {a.variant} s{s} step {step} loss {float(loss):.4f} '
                      f'{time.time() - t0:.0f}s', flush=True)
        m.eval()
        row = dict(item='t5-indep', scheme=a.scheme, variant=a.variant, opt=o, lr=lr, steps=st, seed=s,
                   diverged=bad, elapsed_s=round(time.time() - t0, 1),
                   e_counts=e_counts.tolist() if a.scheme == 'randT' else None)
        with torch.no_grad():
            for K in (1, 2, 3):
                Xv, yv = make(2000, torch.Generator().manual_seed(90_000 + 100 * s + K), K)
                row[f'val_K{K}'] = acc_at(m, Xv, yv, K)
            for K in range(1, 9):
                Xt, yt = make(5000, torch.Generator().manual_seed(80_000 + 100 * s + K), K)
                for TT in range(max(1, K - 1), K + 5):
                    row[f'acc_K{K}_T{TT}'] = acc_at(m, Xt, yt, TT)
            if a.variant == 'add':
                row['alpha'] = float(m.alpha)
            elif a.variant == 'lin':
                row['path_F_norm'] = float(m.Fp.weight.norm())
            else:
                row['path_G2_norm'] = float(m.G2.weight.norm())
        P = 100 * np.mean([row[f'acc_K{K}_T{K}'] for K in (4, 5, 6)])
        H = 100 * np.mean([row[f'acc_K{K}_T{K + 2}'] - row[f'acc_K{K}_T{K}'] for K in (1, 2, 3)])
        row.update(P=P, H=H)
        rec.write(kind='run', **row)
        print(f'{time.strftime("%H:%M:%S")} {a.scheme} {a.variant} s{s}: P {P:.2f} H {H:+.2f} '
              f'D {100 * np.mean([row[f"acc_K{K}_T{K}"] for K in (1, 2, 3)]):.2f} ({time.time() - t0:.0f}s)', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
