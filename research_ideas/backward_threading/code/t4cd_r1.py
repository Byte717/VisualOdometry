"""T4cd repair after review round 1 (verify/T4cd_r1/REVIEW.md, blocking issues B1 and B2). EXPLORATORY.

Written before any run of this script. It changes no pre-registered hypothesis, mark, recorded pick or recorded row.

Question. Are the recorded marks of T4c (HT14, HT15, HT16) and T4d (best loop - plain-param) determined by the
protocol, or do they depend on the float rounding of an equally faithful implementation? Val at K <= 3 saturates
(T4c) and the T4d best-loop pick is a 102-answer margin, so rounding can move the picks.

Faithful implementations (same SPEC_T4 data, streams, inits, grid, scoring and tie rule; only float rounding differs):
  B15  the recorded runs (t4cd_extrap.py / t4cd_hard.py: t3_stack, one 15-net stack per configuration in stage 2,
       10-net stacks in finals).
  U    unstacked (this script): each net trained alone through the frozen forward (tcommon.Looped / common.MLP) with
       torch.optim (SGD momentum 0.9, or Adam with defaults; constant lr). Batches come from the builder's own stream
       functions (t3_extrap.batch_fn, t3_pointer.batch_fn; imported). T4c: the batch is split by K, each group runs
       Looped with T = K, the logits are put back in batch order, loss = mean cross-entropy over the 128 examples.
       Scored with the builder's scoring (t4cd_extrap.evaluate; t3_stack.score).
  S1   the builder's own stacked code (t4cd_extrap.run_stack / t4cd_hard.run_stack, imported) with ONE net per stack
       (secondary; cut first).
  S15  the builder's own stacked code and stack layout, for runs the record lacks (plain_d6 in T4d; finals at a new
       pick). Expected to be bit-equal to what the builder's scripts would write.
Reading rule (fixed now, before any run here):
  - Each implementation picks with t4cd_lib.pick_recipe on its own stage-2 counts (the recorded literal tie rule:
    fewer steps, then the smaller lr, then SGD before Adam). The other reading (fewer steps, then SGD before Adam, then
    the smaller lr) is reported beside it. T4d best loop: most val answers, then fewer MACs, parameters, variant order.
  - A recorded mark is "determined by the protocol" only if the picks of every implementation give the same mark;
    otherwise "not determined by the protocol". The recorded (B15) mark stays the pre-registered result.
  - Marks at an implementation's picks are computed (a) with the stacked 10-net finals at those recipes (recorded
    finals, shared and near-tie runs; S15 runs where missing) and, for U, (b) with U's own finals (fully U protocol).

Usage (from code/):
  t4cd_r1.py c_s2u            T4c stage 2, U (60 runs; val at 5,000 and 20,000 steps)
  t4cd_r1.py c_finu           T4c finals, U, seeds 0-9, at the recorded picks and at U's own picks
  t4cd_r1.py c_s2s1           T4c stage 2, S1 (secondary)
  t4cd_r1.py c_fins           T4c stacked finals (S15) at any U or S1 pick that has no stacked final yet
  t4cd_r1.py d_plain6         T4d plain_d6 (plain-param of lin) with the builder's stack layout: stage 2, pick, finals
  t4cd_r1.py d_s2u            T4d stage 2, U: the 4 loops, then the plain-param depth of U's best loop
  t4cd_r1.py d_finu           T4d finals, U, seeds 0-9: U's best loop and its plain-param at U's picks; mlp_23_T6,
                              plain_d7 and plain_d5 at the recorded picks
  t4cd_r1.py d_s2s1           T4d stage 2, S1, the 4 loops (+ the plain-param depth of S1's best loop) (secondary)
  t4cd_r1.py d_fins           T4d stacked finals (S15) for an S1 best loop / plain-param pick that lacks them
  t4cd_r1.py kswap            T4c K-input check on the saved final and shared nets (inference only)
  add --smoke for a tiny code check (records t4cd_r1_smoke_*).
Rows: results/t4cd_r1_c.jsonl (T4c), results/t4cd_r1_d.jsonl (T4d), results/t4cd_r1_kswap.jsonl. Append-only;
finished runs are skipped on restart.
"""
import os
import time
import traceback

import torch
import torch.nn.functional as Fn

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_extrap as E
import t3_pointer as TP
import t4cd_lib as LB
import t4cd_extrap as X
import t4cd_hard as H

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = sorted(set(X.CODE + H.CODE + [os.path.abspath(__file__)]))
REC_C, REC_D, REC_K = 't4cd_r1_c', 't4cd_r1_d', 't4cd_r1_kswap'
KSWAP_LIMIT = None
log = E.log


def opt_of(m, o, lr):
    if o == 'sgd':
        return torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    return torch.optim.Adam(m.parameters(), lr=lr)


def rows_of(name):
    return [r for r in LB.read(name) if 'error' not in r]


# ----------------------------------------------------------------------------- T4c

def c_done(impl, stage):
    return {(r['variant'], r['opt'], r['lr'], r['steps'], r['seed']) for r in rows_of(REC_C)
            if r['impl'] == impl and r['stage'] == stage}


def c_train_u(rec, data, v, o, lr, steps, s, ckpts, read_test, stage, why):
    i, j = X.PAIR
    d_in = data(s)['P']['d_in']
    m = E.make_loop(v, i, j, 3 + X.C0, s, d_in)
    meta = X.meta(f'{stage}-U', v, i, j, stage=stage, impl='U', opt=o, lr=lr, seed=s, why=why)
    opt = opt_of(m, o, lr)
    bf = E.batch_fn([s], [X.C0], data)
    bad = False
    t0 = time.time()
    try:
        for step in range(1, steps + 1):
            Xb, yb, Tex = bf(step)
            Xb, yb, Tex = Xb[0], yb[0], Tex[0]
            idxs, parts = [], []
            for K in X.VAL_KS:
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
    log(f'c U {stage} {v} {o} {lr} s{s} {steps} steps {time.time() - t0:.0f}s')


def c_picks(impl):
    """Picks of an implementation from its own stage-2 rows: {v: (o, lr, st, tot, table)}."""
    if impl == 'B15':
        return {v: X.pick(v) for v in LB.VARIANTS}
    rows = [r for r in rows_of(REC_C) if r['impl'] == impl and r['stage'] == 's2']
    return {v: LB.pick_recipe(LB.totals_from_rows([r for r in rows if r['variant'] == v], 6000))
            for v in LB.VARIANTS}


def c_s2(impl):
    rec = T.Recorder(REC_C, CODE)
    data = X.Data()
    i, j = X.PAIR
    dn = c_done(impl, 's2')
    for v in LB.VARIANTS:
        for o, lr in LB.OPT_GRID:
            for s in LB.TUNE:
                if all((v, o, lr, st, s) in dn for st in LB.STEPS_GRID):
                    continue
                if impl == 'U':
                    c_train_u(rec, data, v, o, lr, max(LB.STEPS_GRID), s, set(LB.STEPS_GRID), False, 's2', 'stage 2')
                else:
                    t0 = time.time()
                    meta = X.meta('s2-S1', v, i, j, stage='s2', impl='S1', opt=o, lr=lr, seed=s, why='stage 2')
                    mod = E.make_loop(v, i, j, 3 + X.C0, s, data(s)['P']['d_in'])
                    X.run_stack(rec, [meta], [mod], [o], [lr], data, max(LB.STEPS_GRID), LB.STEPS_GRID,
                                read_test=False)
                    log(f'c S1 s2 {v} {o} {lr} s{s} {time.time() - t0:.0f}s')


def c_finu():
    rec = T.Recorder(REC_C, CODE)
    data = X.Data()
    jobs = {}
    for src in ('B15', 'U'):
        for v, p in c_picks(src).items():
            jobs.setdefault((v, p[0], p[1], p[2]), []).append(f'{src} pick')
    dn = c_done('U', 'final')
    for (v, o, lr, st), why in sorted(jobs.items(), key=lambda kv: (LB.VARIANTS.index(kv[0][0]), kv[0][1:])):
        log(f'c U final {v} {o} {lr} {st}: {why}')
        for s in LB.FINAL:
            if (v, o, lr, st, s) not in dn:
                c_train_u(rec, data, v, o, lr, st, s, {st}, True, 'final', ', '.join(why))


def c_stacked_have():
    """Recipes with 10-net stacked finals on seeds 0-9: recorded finals / shared / near-tie, and S15 runs here."""
    have = {(r['variant'], r['opt'], r['lr'], r['steps']) for r in LB.read(X.REC)
            if r['protocol'] in ('final', 'shared') and 'error' not in r}
    have |= {(r['variant'], r['opt'], r['lr'], r['steps']) for r in LB.read('t4cd_extrap_neartie') if 'error' not in r}
    have |= {(r['variant'], r['opt'], r['lr'], r['steps']) for r in rows_of(REC_C)
             if r['impl'] == 'S15' and r['stage'] == 'final'}
    return have


def c_fins():
    rec = T.Recorder(REC_C, CODE)
    data = X.Data()
    i, j = X.PAIR
    for impl in ('U', 'S1'):
        rows = [r for r in rows_of(REC_C) if r['impl'] == impl and r['stage'] == 's2']
        if not rows:
            continue
        for v, (o, lr, st, tot, _) in c_picks(impl).items():
            if (v, o, lr, st) in c_stacked_have():
                continue
            log(f'c S15 final {v} {o} {lr} {st} ({impl} pick)')
            metas = [X.meta('final-S15', v, i, j, stage='final', impl='S15', opt=o, lr=lr, seed=s,
                            why=f'{impl} pick', tuning_val_count=tot) for s in LB.FINAL]
            mods = [E.make_loop(v, i, j, 3 + X.C0, s, data(s)['P']['d_in']) for s in LB.FINAL]
            X.run_stack(rec, metas, mods, [o] * len(mods), [lr] * len(mods), data, st, [st], read_test=True)


# ----------------------------------------------------------------------------- T4d

def d_done(impl, stage):
    return {(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']) for r in rows_of(REC_D)
            if r['impl'] == impl and r['stage'] == stage}


def d_model(cfg, s):
    if cfg.startswith('plain_d'):
        return H.make_plain(int(cfg[7:]), s)
    return H.make_loop(cfg.split('_')[0], s)


def d_meta(cfg, **kw):
    if cfg.startswith('plain_d'):
        return H.meta_plain(int(cfg[7:]), **kw)
    return H.meta_loop(cfg.split('_')[0], **kw)


def d_train_u(rec, tasks, cfg, o, lr, steps, s, ckpts, read_test, stage, why):
    m = d_model(cfg, s)
    meta = d_meta(cfg, stage=stage, impl='U', opt=o, lr=lr, seed=s, why=why)
    opt = opt_of(m, o, lr)
    bf = TP.batch_fn([(H.KK, s)], tasks)
    P = tasks(H.KK, s)
    bad = False
    t0 = time.time()
    try:
        for step in range(1, steps + 1):
            Xb, yb = bf(step)
            loss = Fn.cross_entropy(m(Xb[0]), yb[0])
            bad |= not bool(torch.isfinite(loss))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in ckpts:
                vmaj, tmaj = S.majority_rate(P['yva']), S.majority_rate(P['yte'])
                va, vl, fin = S.score(m, P['Xva'], P['yva'], H.NN, vmaj)
                macs = S.macs_of(m)
                row = dict(meta, steps=step, from_checkpoint=(step != steps), val=va,
                           val_count=LB.count(va, len(P['yva'])), val_loss=vl, val_majority=vmaj, test_majority=tmaj,
                           diverged=bool(bad) or not fin, finite=fin, params=S.n_params(m), macs=macs,
                           train_macs=3 * macs * H.BATCH * step, batch=H.BATCH, elapsed_s=round(time.time() - t0, 1))
                row.update(H.path_sizes(m))
                if read_test and step == steps:
                    te, tl, fin2 = S.score(m, P['Xte'], P['yte'], H.NN, tmaj)
                    row.update(test=te, test_loss=tl, finite_test=fin2)
                rec.write(**row)
    except Exception as e:
        log('ERROR ' + repr(e))
        traceback.print_exc()
        rec.write(**dict(meta, steps=steps, error=repr(e)))
    log(f'd U {stage} {cfg} {o} {lr} s{s} {steps} steps {time.time() - t0:.0f}s')


def d_pick(impl, cfg):
    if impl == 'B15':
        return H.pick_cfg(cfg)
    rows = [r for r in rows_of(REC_D) if r['impl'] == impl and r['stage'] == 's2' and r['cfg'] == cfg]
    return LB.pick_recipe(LB.totals_from_rows(rows, 5000))


def d_best(impl):
    """Best loop of an implementation (most val answers at its own pick; then fewer MACs, parameters, variant
    order: the rule of t4cd_hard.best_loop), and the plain-param depth of that loop."""
    picks = {v: d_pick(impl, H.loop_cfg(v)) for v in LB.VARIANTS}
    order = sorted(LB.VARIANTS, key=lambda v: (-picks[v][3], H.make_loop(v, 0).macs(),
                                              S.n_params(H.make_loop(v, 0)), LB.VARIANTS.index(v)))
    v = order[0]
    return v, picks, order, H.depths_for(v)['hd-plain-param']


def d_s2_one(rec, tasks, impl, cfg, dn):
    for o, lr in LB.OPT_GRID:
        for s in LB.TUNE:
            if all((cfg, o, lr, st, s) in dn for st in LB.STEPS_GRID):
                continue
            if impl == 'U':
                d_train_u(rec, tasks, cfg, o, lr, max(LB.STEPS_GRID), s, set(LB.STEPS_GRID), False, 's2', 'stage 2')
            else:
                t0 = time.time()
                meta = d_meta(cfg, stage='s2', impl='S1', opt=o, lr=lr, seed=s, why='stage 2')
                H.run_stack(rec, [meta], [d_model(cfg, s)], [o], [lr], [(H.KK, s)], tasks, max(LB.STEPS_GRID),
                            LB.STEPS_GRID, read_test=False)
                log(f'd S1 s2 {cfg} {o} {lr} s{s} {time.time() - t0:.0f}s')


def d_s2(impl):
    rec = T.Recorder(REC_D, CODE)
    tasks = H.Tasks()
    for v in LB.VARIANTS:
        d_s2_one(rec, tasks, impl, H.loop_cfg(v), d_done(impl, 's2'))
    v, picks, order, dp = d_best(impl)
    log(f'd {impl}: loop picks ' + '; '.join(f'{u} {p[0]} {p[1]} {p[2]} {p[3]}' for u, p in picks.items()) +
        f'; best loop {v}; plain-param depth {dp}')
    d_s2_one(rec, tasks, impl, f'plain_d{dp}', d_done(impl, 's2'))
    o, lr, st, tot, _ = d_pick(impl, f'plain_d{dp}')
    log(f'd {impl}: plain_d{dp} pick {o} {lr} {st} {tot}')


def d_finu():
    rec = T.Recorder(REC_D, CODE)
    tasks = H.Tasks()
    v, picks, order, dp = d_best('U')
    jobs = {}
    for cfg in (H.loop_cfg(v), f'plain_d{dp}'):
        o, lr, st, _, _ = d_pick('U', cfg)
        jobs.setdefault((cfg, o, lr, st), []).append('U pick (U best loop and its plain-param)')
    pk = [r for r in LB.read(H.REC) if r.get('stage') == 'pick'][-1]
    deps = pk['plain_depths']
    for cfg in (H.loop_cfg(pk['best_variant']), f"plain_d{deps['hd-plain-param']}", f"plain_d{deps['hd-plain-same']}"):
        o, lr, st, _, _ = H.pick_cfg(cfg)
        jobs.setdefault((cfg, o, lr, st), []).append('recorded pick')
    dn = d_done('U', 'final')
    for (cfg, o, lr, st), why in sorted(jobs.items()):
        log(f'd U final {cfg} {o} {lr} {st}: {why}')
        for s in LB.FINAL:
            if (cfg, o, lr, st, s) not in dn:
                d_train_u(rec, tasks, cfg, o, lr, st, s, {st}, True, 'final', ', '.join(why))


def d_stacked_have():
    have = {(r['cfg'], r['opt'], r['lr'], r['steps']) for r in LB.read(H.REC)
            if r.get('stage') == 'final' and 'error' not in r}
    have |= {(r['cfg'], r['opt'], r['lr'], r['steps']) for r in rows_of(REC_D)
             if r['impl'] == 'S15' and r['stage'] == 'final'}
    return have


def d_stacked_final(rec, tasks, cfg, o, lr, st, tot, why):
    metas = [d_meta(cfg, stage='final', impl='S15', opt=o, lr=lr, seed=s, why=why, tuning_val_count=tot)
             for s in LB.FINAL]
    mods = [d_model(cfg, s) for s in LB.FINAL]
    H.run_stack(rec, metas, mods, [o] * len(mods), [lr] * len(mods), [(H.KK, s) for s in LB.FINAL], tasks, st, [st],
                read_test=True)


def d_plain6():
    """Builder's code and stack layout: stage 2 of plain_d6 (one 15-net stack), its pick, finals (10-net stack)."""
    rec = T.Recorder(REC_D, CODE)
    tasks = H.Tasks()
    cfg = 'plain_d6'
    assert H.depths_for('lin')['hd-plain-param'] == 6
    dn = d_done('S15', 's2')
    keys, metas, kinds, lrs, mods = [], [], [], [], []
    for o, lr in LB.OPT_GRID:
        for s in LB.TUNE:
            if all((cfg, o, lr, st, s) in dn for st in LB.STEPS_GRID):
                continue
            keys.append((H.KK, s)); kinds.append(o); lrs.append(lr)
            metas.append(d_meta(cfg, stage='s2', impl='S15', opt=o, lr=lr, seed=s, why='plain-param of lin'))
            mods.append(d_model(cfg, s))
    if mods:
        t0 = time.time()
        H.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
        log(f'd S15 s2 {cfg} ({len(mods)} nets) {time.time() - t0:.0f}s')
    rows = [r for r in rows_of(REC_D) if r['impl'] == 'S15' and r['stage'] == 's2' and r['cfg'] == cfg]
    o, lr, st, tot, table = LB.pick_recipe(LB.totals_from_rows(rows, 5000))
    log(f'd S15 {cfg} pick {o} {lr} {st} {tot}; top {table[:3]}')
    if (cfg, o, lr, st) not in d_stacked_have():
        d_stacked_final(rec, tasks, cfg, o, lr, st, tot, 'plain-param of lin (S15 pick)')


def d_fins():
    """Stacked finals (S15) for the S1 best loop and its plain-param at S1's picks when the record lacks them. The
    plain-param pick is S1's own pick of that depth."""
    rec = T.Recorder(REC_D, CODE)
    tasks = H.Tasks()
    rows = [r for r in rows_of(REC_D) if r['impl'] == 'S1' and r['stage'] == 's2']
    if not rows:
        return
    v, picks, order, dp = d_best('S1')
    for cfg in (H.loop_cfg(v), f'plain_d{dp}'):
        o, lr, st, tot, _ = d_pick('S1', cfg)
        if (cfg, o, lr, st) not in d_stacked_have():
            log(f'd S15 final {cfg} {o} {lr} {st} (S1 pick)')
            d_stacked_final(rec, tasks, cfg, o, lr, st, tot, 'S1 pick')


# ----------------------------------------------------------------------------- K-input check

@torch.no_grad()
def kswap():
    """Saved T4c final and shared nets. On the K = 1-3 test sets, the one-hot K replaced by another TRAINED value
    K' in {1, 2, 3} (T = K passes): share of predictions unchanged, accuracy. On K = 4-8 the never-trained K bit
    replaced by each trained K', or zeroed, at T = K. Built-in check: the reloaded net reproduces its recorded
    acc(K, K) for every K (exact)."""
    rec = T.Recorder(REC_K, CODE)
    data = X.Data()
    done = {(r['protocol'], r['cfg'], r['seed']) for r in rows_of(REC_K)}
    kb = E.N * E.N + E.N
    todo = [r for r in LB.read('t4cd_extrap') if r['protocol'] in ('final', 'shared') and 'error' not in r]
    for r in todo[:KSWAP_LIMIT]:
        if (r['protocol'], r['cfg'], r['seed']) in done:
            continue
        s = r['seed']
        m = E.make_loop(r['variant'], r['i'], r['j'], 3 + X.C0, s, data(s)['P']['d_in'])
        m.load_state_dict(torch.load(os.path.join(X.NETS, r['net_file']), weights_only=True))
        m.eval()
        out = dict(item='t4c-kswap', protocol=r['protocol'], variant=r['variant'], cfg=r['cfg'], opt=r['opt'],
                   lr=r['lr'], steps=r['steps'], seed=s, net_file=r['net_file'])
        ok = True
        for K in X.TEST_KS:
            Xin, y = data(s)['test'][K]
            pred = m(Xin, T=K + X.C0).argmax(-1)
            a0 = float((pred == y).float().mean())
            ok &= (S.score(E.AtT(m, K + X.C0), Xin, y, E.N, S.majority_rate(y))[0] == r[f'test_K{K}'])
            out[f'acc_K{K}'] = a0
            for Kp in X.VAL_KS:
                if Kp == K:
                    continue
                X2 = Xin.clone()
                X2[:, kb:] = 0.0
                X2[:, kb + Kp - 1] = 1.0
                p2 = m(X2, T=K + X.C0).argmax(-1)
                out[f'same_K{K}_as{Kp}'] = float((p2 == pred).float().mean())
                out[f'acc_K{K}_as{Kp}'] = float((p2 == y).float().mean())
            X0 = Xin.clone()
            X0[:, kb:] = 0.0
            out[f'acc_K{K}_zero'] = float((m(X0, T=K + X.C0).argmax(-1) == y).float().mean())
        out['reload_check'] = bool(ok)
        rec.write(**out)
    log('kswap done')


def main(argc: int, *argv: str) -> int:
    global REC_C, REC_D, REC_K, KSWAP_LIMIT
    modes = ('c_s2u', 'c_finu', 'c_s2s1', 'c_fins', 'd_plain6', 'd_s2u', 'd_finu', 'd_s2s1', 'd_fins', 'kswap')
    args = list(argv[1:])
    smoke = '--smoke' in args
    args = [a for a in args if a != '--smoke']
    if len(args) != 1 or args[0] not in modes:
        raise SystemExit('mode: ' + ' | '.join(modes) + ' [--smoke]')
    if smoke:
        REC_C, REC_D, REC_K = 't4cd_r1_smoke_c', 't4cd_r1_smoke_d', 't4cd_r1_smoke_kswap'
        X.REC, H.REC = 't4cd_smoke_extrap', 't4cd_smoke_hard'      # the builder's smoke records (same tiny grid)
        KSWAP_LIMIT = 2
        LB.STEPS_GRID[:] = [20, 40]
        LB.OPT_GRID[:] = [('sgd', 0.03), ('adam', 0.003)]
        LB.FINAL[:] = [0, 1]
    C.setup(1)
    mode = args[0]
    t0 = time.time()
    if mode == 'c_s2u':
        c_s2('U')
    elif mode == 'c_s2s1':
        c_s2('S1')
    elif mode == 'c_finu':
        c_finu()
    elif mode == 'c_fins':
        c_fins()
    elif mode == 'd_plain6':
        d_plain6()
    elif mode == 'd_s2u':
        d_s2('U')
    elif mode == 'd_s2s1':
        d_s2('S1')
    elif mode == 'd_finu':
        d_finu()
    elif mode == 'd_fins':
        d_fins()
    else:
        kswap()
    log(f'{mode} done in {time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
