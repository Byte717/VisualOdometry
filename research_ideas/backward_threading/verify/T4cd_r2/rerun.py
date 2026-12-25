"""Review T4cd round 2: reruns with the builder's own code (imported, not copied), and two further faithful
implementations of T4c stage 2. Rows are written only to verify/T4cd_r2/. No nets are saved.

Usage (from this folder):  rerun.py <mode> [args]
Bit-for-bit reruns (builder code, same stack composition and order as the recorded rows):
  c_final v1,v2,..        T4c finals at the recipe of the builder's final rows (10-net stack, seeds 0-9)
  c_s2 v                  T4c stage 2 of one variant (one 15-net stack: OPT_GRID x tuning seeds)
  c_nt v:o:lr:st          T4c near-tie / stacked finals at a recipe (10-net stack, seeds 0-9)
  c_uf v:o:lr:st:s+s      T4c U finals (t4cd_r1.c_train_u), given seeds
  c_us2 v:o:lr:s+s        T4c U stage 2 (20,000 steps, checkpoint 5,000), given tuning seeds
  c_s1 v:o:lr:s+s         T4c S1 stage 2 (builder run_stack with one net), given tuning seeds
  d_final cfg1,cfg2,..    T4d finals at the builder's recorded final recipe (10-net stack, seeds 0-9)
  d_plain6                T4d S15 plain_d6: stage 2 (one 15-net stack) and finals at its pick (10-net stack)
  d_uf cfg:o:lr:st:s+s    T4d U finals (t4cd_r1.d_train_u)
  d_us2 cfg:o:lr:s+s      T4d U stage 2
  d_s1 cfg:o:lr:s+s       T4d S1 stage 2
New faithful implementations of T4c stage 2 (same data, streams, inits, grid, scoring; only float rounding differs):
  c_s3                    S3: the builder's stacked code with one 3-net stack per (variant, optimiser, lr), i.e. the
                          three tuning seeds of one recipe train together (impl 'S3')
  c_ug                    Ug: unstacked like t4cd_r1 U (frozen forward per K group, torch.optim), but the loss is
                          written as sum over K groups of (n_K / 128) x mean cross-entropy of the group (the same
                          function as the mean over the batch) (impl 'Ug')
  c_ugf v:o:lr:st         Ug finals, seeds 0-9, at a recipe (impl 'Ug', stage 'final')
  c_s3f v:o:lr:st         (not used unless needed) S3-type finals = c_nt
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

from tcommon import C  # noqa: E402
import t3_extrap as E  # noqa: E402
import t4cd_lib as LB  # noqa: E402
import t4cd_extrap as X  # noqa: E402
import t4cd_hard as H  # noqa: E402
import t4cd_r1 as R1  # noqa: E402

CODE = sorted(set(R1.CODE + [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py')]))


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def seeds_of(txt):
    return [int(x) for x in txt.split('+')]


def recipe(txt):
    p = txt.split(':')
    return p[0], p[1], float(p[2]), p[3:]


# ----------------------------------------------------------------------------- T4c

def c_final(rec, data, variants):
    i, j = X.PAIR
    rows = [r for r in V.builder('t4cd_extrap') if r['protocol'] == 'final']
    for v in variants:
        rr = sorted([r for r in rows if r['variant'] == v], key=lambda r: r['seed'])
        o, lr, st = rr[0]['opt'], rr[0]['lr'], rr[0]['steps']
        tot = rr[0]['tuning_val_count']
        metas = [X.meta('final', v, i, j, stage='final', opt=o, lr=lr, seed=s, tuning_val_count=tot,
                        tuning_val=tot / 18000) for s in LB.FINAL]
        mods = [E.make_loop(v, i, j, 3, s, data(s)['P']['d_in']) for s in LB.FINAL]
        t0 = time.time()
        X.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, data, st, [st], read_test=True, save=False)
        log(f'c_final {v} {o} {lr} {st} done in {time.time() - t0:.0f}s')


def c_s2(rec, data, v):
    i, j = X.PAIR
    metas, mods, kinds, lrs = [], [], [], []
    for o, lr in LB.OPT_GRID:
        for s in LB.TUNE:
            metas.append(X.meta('s2', v, i, j, stage='s2', opt=o, lr=lr, seed=s))
            mods.append(E.make_loop(v, i, j, 3, s, data(s)['P']['d_in']))
            kinds.append(o); lrs.append(lr)
    t0 = time.time()
    X.run_stack(rec, metas, mods, kinds, lrs, data, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
    log(f'c_s2 {v} done in {time.time() - t0:.0f}s')


def c_nt(rec, data, v, o, lr, st, protocol='neartie', impl=None):
    i, j = X.PAIR
    kw = {} if impl is None else dict(impl=impl)
    metas = [X.meta(protocol, v, i, j, stage='final', opt=o, lr=lr, seed=s, **kw) for s in LB.FINAL]
    mods = [E.make_loop(v, i, j, 3, s, data(s)['P']['d_in']) for s in LB.FINAL]
    t0 = time.time()
    X.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, data, st, [st], read_test=True, save=False)
    log(f'c_nt {v} {o} {lr} {st} done in {time.time() - t0:.0f}s')


def c_s1(rec, data, v, o, lr, seeds):
    i, j = X.PAIR
    for s in seeds:
        t0 = time.time()
        meta = X.meta('s2-S1', v, i, j, stage='s2', impl='S1', opt=o, lr=lr, seed=s, why='stage 2')
        mod = E.make_loop(v, i, j, 3, s, data(s)['P']['d_in'])
        X.run_stack(rec, [meta], [mod], [o], [lr], data, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
        log(f'c S1 s2 {v} {o} {lr} s{s} {time.time() - t0:.0f}s')


def c_s3(rec, data):
    """S3: one 3-net stack per (variant, optimiser, lr) over the tuning seeds."""
    i, j = X.PAIR
    done = {(r['variant'], r['opt'], r['lr']) for r in V.mine('impl_c_s3') if 'error' not in r and r['steps'] == 20000}
    for v in LB.VARIANTS:
        for o, lr in LB.OPT_GRID:
            if (v, o, lr) in done:
                continue
            metas = [X.meta('s2-S3', v, i, j, stage='s2', impl='S3', opt=o, lr=lr, seed=s, why='stage 2')
                     for s in LB.TUNE]
            mods = [E.make_loop(v, i, j, 3, s, data(s)['P']['d_in']) for s in LB.TUNE]
            t0 = time.time()
            X.run_stack(rec, metas, mods, [o] * 3, [lr] * 3, data, max(LB.STEPS_GRID), LB.STEPS_GRID,
                        read_test=False)
            log(f'c S3 s2 {v} {o} {lr} {time.time() - t0:.0f}s')


def c_train_ug(rec, data, v, o, lr, steps, s, ckpts, read_test, stage, why):
    """Same as t4cd_r1.c_train_u except the loss: sum over K groups of (n_K / B) x the group's mean cross-entropy."""
    i, j = X.PAIR
    d_in = data(s)['P']['d_in']
    m = E.make_loop(v, i, j, 3 + X.C0, s, d_in)
    meta = X.meta(f'{stage}-Ug', v, i, j, stage=stage, impl='Ug', opt=o, lr=lr, seed=s, why=why)
    opt = R1.opt_of(m, o, lr)
    bf = E.batch_fn([s], [X.C0], data)
    bad = False
    t0 = time.time()
    try:
        for step in range(1, steps + 1):
            Xb, yb, Tex = bf(step)
            Xb, yb, Tex = Xb[0], yb[0], Tex[0]
            B = len(yb)
            loss = 0.0
            for K in X.VAL_KS:
                idx = (Tex == K + X.C0).nonzero(as_tuple=True)[0]
                if len(idx):
                    loss = loss + (len(idx) / B) * Fn.cross_entropy(m(Xb[idx], T=K + X.C0), yb[idx])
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
    log(f'c Ug {stage} {v} {o} {lr} s{s} {steps} steps {time.time() - t0:.0f}s')


def c_ug(rec, data):
    done = {(r['variant'], r['opt'], r['lr'], r['seed']) for r in V.mine('impl_c_ug')
            if 'error' not in r and r['stage'] == 's2' and r['steps'] == 20000}
    for v in LB.VARIANTS:
        for o, lr in LB.OPT_GRID:
            for s in LB.TUNE:
                if (v, o, lr, s) in done:
                    continue
                c_train_ug(rec, data, v, o, lr, max(LB.STEPS_GRID), s, set(LB.STEPS_GRID), False, 's2', 'stage 2')


# ----------------------------------------------------------------------------- T4d

def d_final(rec, tasks, cfgs):
    rows = [r for r in V.builder('t4cd_hard') if r.get('stage') == 'final']
    for cfg in cfgs:
        rr = sorted([r for r in rows if r['cfg'] == cfg], key=lambda r: r['seed'])
        o, lr, st, tot = rr[0]['opt'], rr[0]['lr'], rr[0]['steps'], rr[0]['tuning_val_count']
        if cfg.startswith('plain_d'):
            d = int(cfg[7:])
            metas = [H.meta_plain(d, arms=rr[0]['arms'], matched_loop=rr[0]['matched_loop'], stage='final', opt=o,
                                  lr=lr, seed=s, tuning_val_count=tot, tuning_val=tot / 15000) for s in LB.FINAL]
        else:
            metas = [H.meta_loop(cfg.split('_')[0], stage='final', opt=o, lr=lr, seed=s, tuning_val_count=tot,
                                 tuning_val=tot / 15000) for s in LB.FINAL]
        mods = [R1.d_model(cfg, s) for s in LB.FINAL]
        t0 = time.time()
        H.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, [(H.KK, s) for s in LB.FINAL], tasks, st, [st],
                    read_test=True, save=False)
        log(f'd_final {cfg} {o} {lr} {st} done in {time.time() - t0:.0f}s')


def d_plain6(rec, tasks):
    cfg = 'plain_d6'
    keys, metas, kinds, lrs, mods = [], [], [], [], []
    for o, lr in LB.OPT_GRID:
        for s in LB.TUNE:
            keys.append((H.KK, s)); kinds.append(o); lrs.append(lr)
            metas.append(R1.d_meta(cfg, stage='s2', impl='S15', opt=o, lr=lr, seed=s, why='plain-param of lin'))
            mods.append(R1.d_model(cfg, s))
    t0 = time.time()
    H.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
    log(f'd S15 s2 {cfg} {time.time() - t0:.0f}s')
    rows = [r for r in V.mine('rerun_d_plain6') if r['stage'] == 's2']
    o, lr, st, tot, table = LB.pick_recipe(LB.totals_from_rows(rows, 5000))
    log(f'd S15 {cfg} pick {o} {lr} {st} {tot}')
    metas = [R1.d_meta(cfg, stage='final', impl='S15', opt=o, lr=lr, seed=s, why='plain-param of lin (S15 pick)',
                       tuning_val_count=tot) for s in LB.FINAL]
    mods = [R1.d_model(cfg, s) for s in LB.FINAL]
    H.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, [(H.KK, s) for s in LB.FINAL], tasks, st, [st],
                read_test=True)
    log(f'd S15 final {cfg} done')


def d_s1(rec, tasks, cfg, o, lr, seeds):
    for s in seeds:
        t0 = time.time()
        meta = R1.d_meta(cfg, stage='s2', impl='S1', opt=o, lr=lr, seed=s, why='stage 2')
        H.run_stack(rec, [meta], [R1.d_model(cfg, s)], [o], [lr], [(H.KK, s)], tasks, max(LB.STEPS_GRID),
                    LB.STEPS_GRID, read_test=False)
        log(f'd S1 s2 {cfg} {o} {lr} s{s} {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    mode = argv[1]
    args = list(argv[2:])
    t0 = time.time()
    if mode.startswith('c_'):
        data = X.Data()
    else:
        tasks = H.Tasks()
    if mode == 'c_final':
        c_final(V.VRec('rerun_c_final', CODE), data, args[0].split(','))
    elif mode == 'c_s2':
        c_s2(V.VRec('rerun_c_s2', CODE), data, args[0])
    elif mode == 'c_nt':
        v, o, lr, rest = recipe(args[0])
        c_nt(V.VRec('rerun_c_nt', CODE), data, v, o, lr, int(rest[0]))
    elif mode == 'c_uf':
        v, o, lr, rest = recipe(args[0])
        rec = V.VRec('rerun_c_u', CODE)
        st = int(rest[0])
        for s in seeds_of(rest[1]):
            R1.c_train_u(rec, data, v, o, lr, st, s, {st}, True, 'final', 'review rerun')
    elif mode == 'c_us2':
        v, o, lr, rest = recipe(args[0])
        rec = V.VRec('rerun_c_u', CODE)
        for s in seeds_of(rest[0]):
            R1.c_train_u(rec, data, v, o, lr, max(LB.STEPS_GRID), s, set(LB.STEPS_GRID), False, 's2', 'stage 2')
    elif mode == 'c_s1':
        v, o, lr, rest = recipe(args[0])
        c_s1(V.VRec('rerun_c_s1', CODE), data, v, o, lr, seeds_of(rest[0]))
    elif mode == 'c_s3':
        c_s3(V.VRec('impl_c_s3', CODE), data)
    elif mode == 'c_ug':
        c_ug(V.VRec('impl_c_ug', CODE), data)
    elif mode == 'c_ugf':
        v, o, lr, rest = recipe(args[0])
        rec = V.VRec('impl_c_ug', CODE)
        st = int(rest[0])
        have = {r['seed'] for r in V.mine('impl_c_ug') if r['stage'] == 'final' and r['variant'] == v
                and (r['opt'], r['lr'], r['steps']) == (o, lr, st) and 'error' not in r}
        for s in LB.FINAL:
            if s not in have:
                c_train_ug(rec, data, v, o, lr, st, s, {st}, True, 'final', 'Ug pick')
    elif mode == 'c_s3f':
        v, o, lr, rest = recipe(args[0])
        c_nt(V.VRec('impl_c_s3', CODE), data, v, o, lr, int(rest[0]), protocol='final-S3', impl='S3')
    elif mode == 'd_final':
        d_final(V.VRec('rerun_d_final', CODE), tasks, args[0].split(','))
    elif mode == 'd_plain6':
        d_plain6(V.VRec('rerun_d_plain6', CODE), tasks)
    elif mode == 'd_uf':
        cfg, o, lr, rest = recipe(args[0])
        rec = V.VRec('rerun_d_u', CODE)
        st = int(rest[0])
        for s in seeds_of(rest[1]):
            R1.d_train_u(rec, tasks, cfg, o, lr, st, s, {st}, True, 'final', 'review rerun')
    elif mode == 'd_us2':
        cfg, o, lr, rest = recipe(args[0])
        rec = V.VRec('rerun_d_u', CODE)
        for s in seeds_of(rest[0]):
            R1.d_train_u(rec, tasks, cfg, o, lr, max(LB.STEPS_GRID), s, set(LB.STEPS_GRID), False, 's2', 'stage 2')
    elif mode == 'd_s1':
        cfg, o, lr, rest = recipe(args[0])
        d_s1(V.VRec('rerun_d_s1', CODE), tasks, cfg, o, lr, seeds_of(rest[0]))
    else:
        raise SystemExit('unknown mode ' + mode)
    log(f'{mode} {args} done in {time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
