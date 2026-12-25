"""Reviewer independent reimplementation (T3 round 2). No t3_* code: frozen constructors (common.MLP, tcommon.Looped),
one net at a time, torch.optim.Adam / torch.optim.SGD(momentum 0.9), frozen loss (common.loss_fn) and evaluation
(common.evaluate), the SPEC's data (tcommon.pointer_task, fresh batches of 128 from a generator seeded 70,000 + seed).
Training is chaotic over 20,000 steps, so this tests marks and orders, not bits.

Parts:
  final  HT8 arms of the repaired protocol at their picked recipes, seeds 0-9:
         K = 4 lin_23_T2 (Adam 0.001 / 20k) and plain_d6 (Adam 0.003 / 20k);
         K = 3 mlp_12_T4 (SGD 0.01 / 20k) and plain_d7 (SGD 0.03 / 20k);
         K = 2 rep_45_T2 and plain_d5 (SGD 0.1 / 5k), seeds 0-1.
  s1     the K = 4 stage-1 near-tie under a third rounding: lin_23_T2, mlp_12_T2, mlp_12_T5, mlp_34_T2 at the SPEC
         stage-1 recipe (Adam 0.001 / 20k), tuning seeds 100-102, val only.

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python indep.py <worker 0|1> <nworkers 2>
"""
import os
import time

import torch

import vrec
from vrec import T, C

W, D_IN, N = 64, 42, 6


def parse(cid):
    v, ij, t = cid.split('_')
    return v, int(ij[0]), int(ij[1]), int(t[1:])


def build(cfg, s):
    if cfg.startswith('plain_d'):
        return C.MLP(D_IN, [W] * int(cfg[7:]), N, seed=s)
    v, i, j, TT = parse(cfg)
    base = C.MLP(D_IN, [W] * 5, N, seed=s)
    return T.Looped(base, i, j, TT, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)


def jobs():
    out = []
    for s in range(10):
        out += [('final', 4, 'lin_23_T2', 'adam', 0.001, 20000, s), ('final', 4, 'plain_d6', 'adam', 0.003, 20000, s),
                ('final', 3, 'mlp_12_T4', 'sgd', 0.01, 20000, s), ('final', 3, 'plain_d7', 'sgd', 0.03, 20000, s)]
    for s in (0, 1):
        out += [('final', 2, 'rep_45_T2', 'sgd', 0.1, 5000, s), ('final', 2, 'plain_d5', 'sgd', 0.1, 5000, s)]
    for cfg in ('lin_23_T2', 'mlp_12_T2', 'mlp_12_T5', 'mlp_34_T2'):
        for s in (100, 101, 102):
            out.append(('s1', 4, cfg, 'adam', 0.001, 20000, s))
    return out


def main(argc: int, *argv: str) -> int:
    wk, nw = int(argv[1]), int(argv[2])
    C.setup(1)
    rec = vrec.VRec('indep', [os.path.abspath(__file__), os.path.join(vrec.HERE, 'vrec.py'),
                              os.path.join(vrec.CODE_DIR, 'tcommon.py'), os.path.join(T.PG_CODE, 'common.py')])
    done = {(r['part'], r['K'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']) for r in vrec.mine('indep')
            if 'error' not in r}
    tasks = {}
    for n, job in enumerate(jobs()):
        if n % nw != wk or job in done:
            continue
        part, K, cfg, opt, lr, steps, s = job
        t0 = time.time()
        if (K, s) not in tasks:
            tasks[(K, s)] = T.pointer_task(n=N, K=K, seed=s)
        P = tasks[(K, s)]
        m = build(cfg, s)
        o = torch.optim.Adam(m.parameters(), lr=lr) if opt == 'adam' else torch.optim.SGD(m.parameters(), lr=lr,
                                                                                           momentum=0.9)
        gen = torch.Generator().manual_seed(70_000 + s)
        div = False
        for step in range(steps):
            X, y = P['sampler'](128, gen)
            loss = C.loss_fn(m(X), y, N)
            if not torch.isfinite(loss):
                div = True
            o.zero_grad()
            loss.backward()
            o.step()
        m.eval()
        with torch.no_grad():
            va, vl = C.evaluate(m, P['Xva'], P['yva'], N)
            row = dict(part=part, K=K, cfg=cfg, opt=opt, lr=lr, steps=steps, seed=s, val=va, val_loss=vl,
                       diverged=div, params=C.n_params(m), elapsed_s=round(time.time() - t0, 1))
            if part == 'final':
                te, tl = C.evaluate(m, P['Xte'], P['yte'], N)
                row.update(test=te, test_loss=tl)
        rec.write(**row)
        print(time.strftime('%H:%M:%S'), job, f"val {va:.4f}", f"test {row.get('test', float('nan')):.4f}",
              f'{time.time() - t0:.0f}s', flush=True)
    print('worker finished', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
