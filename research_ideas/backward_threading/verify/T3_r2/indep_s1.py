"""Reviewer check X3 (T3 round 2): the SPEC stage 1 at K = 4 under a third, unstacked implementation.

The builder's 9-net stacks pick lin_23_T2 at K = 4; the round-1 reviewer's 6-net stacks pick mlp_12_T5. Both are the
same procedure up to float rounding. This runs the SPEC stage 1 (Adam 0.001 / 20,000 steps, all 128 configurations,
tuning seeds 100-102, val only, K = 4) one net at a time with torch.optim.Adam and the frozen modules (indep.build), the
SPEC's data and stream (generator 70,000 + seed), to see which configuration an equally faithful implementation picks.
Configurations are ordered by the builder's 9-net K = 4 total (best first) and dealt round-robin to workers.
Rows: verify/T3_r2/indep_s1.jsonl (restart-safe).

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python indep_s1.py <worker> <nworkers>
"""
import os
import time

import torch

import vrec
from vrec import T, C
from indep import build, N

K, STEPS, LR = 4, 20000, 0.001
TUNE = [100, 101, 102]


def order():
    tot = {}
    for r in vrec.builder('t3_pointer_r1_s1'):
        if r['K'] == K and r['steps'] == STEPS:
            tot[r['cfg']] = tot.get(r['cfg'], 0) + int(round(r['val'] * 5000))
    assert len(tot) == 128
    return sorted(tot, key=lambda c: (-tot[c], c))


def main(argc: int, *argv: str) -> int:
    wk, nw = int(argv[1]), int(argv[2])
    C.setup(1)
    rec = vrec.VRec('indep_s1', [os.path.abspath(__file__), os.path.join(vrec.HERE, 'indep.py'),
                                 os.path.join(vrec.HERE, 'vrec.py'), os.path.join(vrec.CODE_DIR, 'tcommon.py'),
                                 os.path.join(T.PG_CODE, 'common.py')])
    done = {(r['cfg'], r['seed']) for r in vrec.mine('indep_s1') if 'error' not in r}
    tasks = {s: T.pointer_task(n=N, K=K, seed=s) for s in TUNE}
    for n, cid in enumerate(order()):
        if n % nw != wk:
            continue
        for s in TUNE:
            if (cid, s) in done:
                continue
            t0 = time.time()
            P = tasks[s]
            m = build(cid, s)
            o = torch.optim.Adam(m.parameters(), lr=LR)
            gen = torch.Generator().manual_seed(70_000 + s)
            div = False
            for step in range(STEPS):
                X, y = P['sampler'](128, gen)
                loss = C.loss_fn(m(X), y, N)
                div |= not bool(torch.isfinite(loss))
                o.zero_grad()
                loss.backward()
                o.step()
            with torch.no_grad():
                va, vl = C.evaluate(m, P['Xva'], P['yva'], N)
            rec.write(part='s1', K=K, cfg=cid, opt='adam', lr=LR, steps=STEPS, seed=s, val=va, val_loss=vl,
                      diverged=div, rank_9net=n + 1, elapsed_s=round(time.time() - t0, 1))
            print(time.strftime('%H:%M:%S'), n + 1, cid, s, f'val {va:.4f}', f'{time.time() - t0:.0f}s', flush=True)
    print('worker finished', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
