"""Reviewer check X4 (T3 round 2): HT8 at K = 4 under the SPEC protocol, fully unstacked (own torch.optim training of the
frozen modules, one net at a time; no t3_* code), continuing from the unstacked stage 1 (indep_s1.py, pick mlp_34_T2).

  s2     SPEC stage-2 grid {SGD 0.01, 0.03, 0.1; Adam 0.001, 0.003} x {5,000, 20,000 steps} for the loop (mlp_34_T2) and
         its plain-param control (plain_d7: path 8,320 parameters -> round(8,320 / 4,160) = 2 extra layers), tuning
         seeds 100-102, val only (the 5,000-step value is read at step 5,000 of the 20,000-step run; constant lr).
  final  each arm at its exact-count stage-2 pick (ties: fewer steps, then earlier grid entry), seeds 0-9 and 10-19,
         test read once.
Rows: verify/T3_r2/indep_k4.jsonl (restart-safe).

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python indep_k4.py s2|final <worker> <nworkers>
"""
import os
import time

import torch

import vrec
from vrec import T, C
from indep import build, N

K = 4
ARMS = ['mlp_34_T2', 'plain_d7']
GRID = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
TUNE = [100, 101, 102]


def train(cfg, s, opt, lr, steps, ckpts, P):
    m = build(cfg, s)
    o = torch.optim.Adam(m.parameters(), lr=lr) if opt == 'adam' else torch.optim.SGD(m.parameters(), lr=lr,
                                                                                       momentum=0.9)
    gen = torch.Generator().manual_seed(70_000 + s)
    div = False
    out = {}
    for step in range(1, steps + 1):
        X, y = P['sampler'](128, gen)
        loss = C.loss_fn(m(X), y, N)
        div |= not bool(torch.isfinite(loss))
        o.zero_grad()
        loss.backward()
        o.step()
        if step in ckpts:
            with torch.no_grad():
                out[step] = (m, div) + C.evaluate(m, P['Xva'], P['yva'], N)
            if step == steps:
                return out
    return out


def pick(rows, cfg):
    tot = {}
    for r in rows:
        if r['stage'] == 's2' and r['cfg'] == cfg:
            k = (r['opt'], r['lr'], r['steps'])
            tot.setdefault(k, {})[r['seed']] = int(round(r['val'] * 5000)) if r['val'] == r['val'] else 0
    assert len(tot) == 10 and all(sorted(d) == TUNE for d in tot.values()), cfg
    cand = sorted(((sum(tot[(o, lr, st)].values()), -st, -gi, o, lr, st) for gi, (o, lr) in enumerate(GRID)
                   for st in (5000, 20000)), reverse=True)
    return cand[0][3:], cand[0][0]


def main(argc: int, *argv: str) -> int:
    mode, wk, nw = argv[1], int(argv[2]), int(argv[3])
    C.setup(1)
    rec = vrec.VRec('indep_k4', [os.path.abspath(__file__), os.path.join(vrec.HERE, 'indep.py'),
                                 os.path.join(vrec.HERE, 'vrec.py'), os.path.join(vrec.CODE_DIR, 'tcommon.py'),
                                 os.path.join(T.PG_CODE, 'common.py')])
    have = vrec.mine('indep_k4')
    done = {(r['stage'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']) for r in have}
    tasks = {}
    if mode == 's2':
        jobs = [(cfg, o, lr, s) for cfg in ARMS for o, lr in GRID for s in TUNE]
    else:
        jobs = []
        for cfg in ARMS:
            (o, lr, st), tot = pick(have, cfg)
            print(cfg, 'stage-2 pick', o, lr, st, tot, flush=True)
            jobs += [(cfg, o, lr, st, s) for s in list(range(10)) + list(range(10, 20))]
    for n, job in enumerate(jobs):
        if n % nw != wk:
            continue
        t0 = time.time()
        if mode == 's2':
            cfg, o, lr, s = job
            if ('s2', cfg, o, lr, 20000, s) in done:
                continue
            P = tasks.setdefault(s, T.pointer_task(n=N, K=K, seed=s))
            out = train(cfg, s, o, lr, 20000, {5000, 20000}, P)
            for st in (5000, 20000):
                m, div, va, vl = out[st]
                rec.write(stage='s2', K=K, cfg=cfg, opt=o, lr=lr, steps=st, seed=s, val=va, val_loss=vl, diverged=div)
        else:
            cfg, o, lr, st, s = job
            stage = 'final' if s < 10 else 'fresh'
            if (stage, cfg, o, lr, st, s) in done:
                continue
            P = tasks.setdefault(s, T.pointer_task(n=N, K=K, seed=s))
            out = train(cfg, s, o, lr, st, {st}, P)
            m, div, va, vl = out[st]
            with torch.no_grad():
                te, tl = C.evaluate(m, P['Xte'], P['yte'], N)
            rec.write(stage=stage, K=K, cfg=cfg, opt=o, lr=lr, steps=st, seed=s, val=va, val_loss=vl, test=te,
                      test_loss=tl, diverged=div)
        print(time.strftime('%H:%M:%S'), mode, job, f'{time.time() - t0:.0f}s', flush=True)
    print('worker finished', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
