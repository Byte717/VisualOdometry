"""Review T4cd round 2: two more faithful unstacked implementations of T4c stage 2 (and finals), written after S3 and
Ug turned out to round exactly like B15 and U. Same data, batches (t3_extrap.batch_fn), inits (t3_extrap.make_loop),
optimisers (torch.optim, as t4cd_r1 U), checkpoints and scoring (t4cd_extrap.evaluate). Only the order of float
operations differs from U:
  Um  masked forward: the whole batch of 128 runs through one forward in which an example with K hops keeps z after
      its K-th pass (torch.where), exactly the per-example pass count of t3_stack.StackMLP.forward, but with the frozen
      module's own layers (tcommon.phi, Looped.feedback) and one net (identical function to U's per-K groups).
  Uo  U with the K groups processed in the order K = 3, 2, 1 instead of 1, 2, 3 (identical function).
Usage (from this folder):
  impl2.py s2 <Um|Uo> <variants>                      stage 2 of the given variants (OPT_GRID x tuning seeds)
  impl2.py final <Um|Uo> v:o:lr:st                     finals, seeds 0-9, at a recipe
Rows: verify/T4cd_r2/impl_c_<um|uo>.jsonl.
"""
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import tcommon as T  # noqa: E402
from tcommon import C  # noqa: E402
import t3_extrap as E  # noqa: E402
import t4cd_lib as LB  # noqa: E402
import t4cd_extrap as X  # noqa: E402
import t4cd_r1 as R1  # noqa: E402

CODE = sorted(set(R1.CODE + [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py')]))


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def fwd_masked(m, Xb, Tex):
    base = m.base
    h = Xb
    for k in range(1, m.i):
        h = T.phi(base, k, h)
    u = h
    z = u
    for t in range(int(Tex.max())):
        zn = m.feedback(u, z) if t > 0 else z
        for k in range(m.i, m.j + 1):
            zn = T.phi(base, k, zn)
        z = zn if t == 0 else torch.where((t < Tex).unsqueeze(-1), zn, z)
    h = z
    for k in range(m.j + 1, T.n_hidden(base) + 1):
        h = T.phi(base, k, h)
    return base.layers[-1](h)


def train(rec, data, impl, v, o, lr, steps, s, ckpts, read_test, stage, why):
    i, j = X.PAIR
    m = E.make_loop(v, i, j, 3 + X.C0, s, data(s)['P']['d_in'])
    meta = X.meta(f'{stage}-{impl}', v, i, j, stage=stage, impl=impl, opt=o, lr=lr, seed=s, why=why)
    opt = R1.opt_of(m, o, lr)
    bf = E.batch_fn([s], [X.C0], data)
    bad = False
    t0 = time.time()
    try:
        for step in range(1, steps + 1):
            Xb, yb, Tex = bf(step)
            Xb, yb, Tex = Xb[0], yb[0], Tex[0]
            if impl == 'Um':
                out = fwd_masked(m, Xb, Tex)
            else:
                idxs, parts = [], []
                for K in reversed(X.VAL_KS):
                    idx = (Tex == K + X.C0).nonzero(as_tuple=True)[0]
                    if len(idx):
                        idxs.append(idx)
                        parts.append(m(Xb[idx], T=K + X.C0))
                out = torch.zeros(len(yb), E.N).index_put((torch.cat(idxs),), torch.cat(parts))
            loss = Fn.cross_entropy(out, yb)
            bad |= not bool(torch.isfinite(loss))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in ckpts:
                row = dict(meta, steps=step, from_checkpoint=(step != steps), batch=E.BATCH,
                           elapsed_s=round(time.time() - t0, 1))
                row.update(X.evaluate(m, data(s), read_test and step == steps))
                row.update(X.costs(m, step))
                row.update(X.path_sizes(m))
                row['diverged'] = bool(bad) or not all(row[f'val_finite_K{K}'] for K in X.VAL_KS)
                rec.write(**row)
    except Exception as e:
        log('ERROR ' + repr(e))
        traceback.print_exc()
        rec.write(**dict(meta, steps=steps, error=repr(e)))
    log(f'{impl} {stage} {v} {o} {lr} s{s} {steps} steps {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    mode, impl = argv[1], argv[2]
    assert impl in ('Um', 'Uo')
    name = f'impl_c_{impl.lower()}'
    rec = V.VRec(name, CODE)
    data = X.Data()
    have = {(r['stage'], r['variant'], r['opt'], r['lr'], r['steps'], r['seed']) for r in V.mine(name) if 'error' not in r}
    if mode == 's2':
        for v in argv[3].split(','):
            for o, lr in LB.OPT_GRID:
                for s in LB.TUNE:
                    if ('s2', v, o, lr, max(LB.STEPS_GRID), s) in have:
                        continue
                    train(rec, data, impl, v, o, lr, max(LB.STEPS_GRID), s, set(LB.STEPS_GRID), False, 's2', 'stage 2')
    elif mode == 'final':
        p = argv[3].split(':')
        v, o, lr, st = p[0], p[1], float(p[2]), int(p[3])
        for s in LB.FINAL:
            if ('final', v, o, lr, st, s) not in have:
                train(rec, data, impl, v, o, lr, st, s, {st}, True, 'final', f'{impl} pick')
    else:
        raise SystemExit('mode s2 | final')
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
