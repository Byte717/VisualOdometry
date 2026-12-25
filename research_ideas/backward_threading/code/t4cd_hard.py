"""T4d (SPEC_T4.md, secondary, exploratory): a harder in-distribution pointer task, n = 8 and K = 6, no K input.

Usage (from code/):
  t4cd_hard.py s2loop  [--variants rep,add,lin,mlp]   stage 2 of the four looped nets (tuning seeds, val only)
  t4cd_hard.py pick                                   picks per variant, the best loop, the plain depths (recorded)
  t4cd_hard.py s2plain --depths 5 | auto              stage 2 of plain nets of the given depths (auto: same/param/flop)
  t4cd_hard.py final   --which loops | plain          final runs, seeds 0-9, test read once
Rows: results/t4cd_hard.jsonl (append-only; finished runs are skipped on restart).

Task: tcommon.pointer_task(n=8, K=6, seed=s): input pi (64) + start (8) = 72 numbers, 8 classes; val and test 5,000
each (seeds 40,000 + s and 50,000 + s, as in T3 item 1); training batches of 128 drawn fresh every step from
P['sampler'](128, gen), gen = Generator().manual_seed(70_000 + s) (t3_pointer.batch_fn, imported).
Arms (width 64; common.MLP(72, [64] * depth, 8, seed=s)):
  hd-loop          tcommon.Looped(base, 2, 3, T = 6, v), v in rep / add (alpha0 = 1) / lin / mlp (zero path)
  hd-plain-same    5 hidden layers
  hd-plain-param   5 + round(path parameters of the best loop / (w^2 + w)) hidden layers (T3's rule)
  hd-plain-flop    5 + (T - 1)(j - i + 1 + p) hidden layers for the best loop (i = 2: exact MAC match, asserted)
Recipes: OPT_GRID x STEPS_GRID of T3 on val with tuning seeds 100-102, ties as in T4c (t4cd_lib.pick_recipe).
Best loop: the variant with the most correct val answers at its own picked recipe; ties go to fewer MACs, then
fewer parameters, then the order rep, add, lin, mlp. Training is stacked (t3_stack), scoring uses the frozen forward.
"""
import argparse
import os
import time
import traceback

import torch

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_pointer as TP
import t4cd_lib as LB

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = TP.CODE + [os.path.join(HERE, 't4cd_lib.py'), os.path.abspath(__file__)]
REC = 't4cd_hard'
NETS = os.path.join(T.RESULTS, 't4cd_nets')
NN, KK, TL = 8, 6, 6          # nodes, hops, loop passes
W, L = 64, 5
PAIR = (2, 3)
BATCH = TP.BATCH
log = TP.log


class Tasks:
    def __init__(self):
        self.c = {}

    def __call__(self, K, s):
        if (K, s) not in self.c:
            self.c[(K, s)] = T.pointer_task(n=NN, K=K, seed=s)
        return self.c[(K, s)]


def d_in():
    return NN * NN + NN


def make_loop(v, s):
    base = C.MLP(d_in(), [W] * L, NN, seed=s)
    return T.Looped(base, PAIR[0], PAIR[1], TL, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)


def make_plain(depth, s):
    return C.MLP(d_in(), [W] * depth, NN, seed=s)


def loop_cfg(v):
    return f'{v}_{PAIR[0]}{PAIR[1]}_T{TL}'


def path_params(v):
    return sum(p.numel() for p in make_loop(v, 0).path_parameters())


def plain_macs_d(depth):
    return T.plain_macs(make_plain(depth, 0))


def depths_for(v):
    same = L
    param = L + int(round(path_params(v) / (W * W + W)))
    flop = L + (TL - 1) * (PAIR[1] - PAIR[0] + 1 + S.p_of(v))
    assert plain_macs_d(flop) == make_loop(v, 0).macs(), (v, flop)
    return {'hd-plain-same': same, 'hd-plain-param': param, 'hd-plain-flop': flop}


def path_sizes(m):
    out = {}
    if not isinstance(m, T.Looped):
        return out
    with torch.no_grad():
        if m.variant == 'add':
            out['alpha'] = float(m.alpha)
        elif m.variant == 'lin':
            out['path_F_norm'] = float(m.Fp.weight.norm())
        elif m.variant == 'mlp':
            out['path_G1_norm'] = float(m.G1.weight.norm())
            out['path_G2_norm'] = float(m.G2.weight.norm())
    return out


def run_stack(rec, metas, mods, kinds, lrs, keys, tasks, steps, ckpts, read_test, save=False):
    bf = TP.batch_fn(keys, tasks)

    def on_ckpt(step, St, bad, el):
        md = St.max_diff([tasks(*k)['Xva'][:256] for k in keys])
        for g, (mt, m, k) in enumerate(zip(metas, mods, keys)):
            P = tasks(*k)
            vmaj, tmaj = S.majority_rate(P['yva']), S.majority_rate(P['yte'])
            va, vl, fin = S.score(m, P['Xva'], P['yva'], NN, vmaj)
            macs = S.macs_of(m)
            row = dict(mt, steps=step, from_checkpoint=(step != steps), val=va, val_count=LB.count(va, len(P['yva'])),
                       val_loss=vl, val_majority=vmaj, test_majority=tmaj, diverged=bool(bad[g]) or not fin,
                       finite=fin, check_maxdiff=md, params=S.n_params(m), macs=macs,
                       train_macs=3 * macs * BATCH * step, batch=BATCH, elapsed_s=round(el, 1))
            row.update(path_sizes(m))
            if read_test and step == steps:
                te, tl, fin2 = S.score(m, P['Xte'], P['yte'], NN, tmaj)
                row.update(test=te, test_loss=tl, finite_test=fin2)
                if save:
                    os.makedirs(NETS, exist_ok=True)
                    fn = f"t4d_{mt['cfg']}_{mt['opt']}{mt['lr']}_{step}_s{mt['seed']}.pt"
                    torch.save(m.state_dict(), os.path.join(NETS, fn))
                    row['net_file'] = fn
            rec.write(**row)
    try:
        S.train_stack(mods, kinds, lrs, bf, steps, set(ckpts), on_ckpt, NN, log=log, log_every=5000)
    except Exception as e:
        log('ERROR ' + repr(e))
        traceback.print_exc()
        for mt in metas:
            rec.write(**dict(mt, steps=steps, error=repr(e)))


def done(stage):
    return {(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']) for r in LB.read(REC)
            if r.get('stage') == stage and 'error' not in r}


def meta_loop(v, **kw):
    return dict(item='t4d', arm='hd-loop', task=f'pointer_n{NN}_K{KK}', n=NN, K=KK, cfg=loop_cfg(v), variant=v,
                i=PAIR[0], j=PAIR[1], T=TL, p=S.p_of(v), depth=L, width=W, alpha0=1.0 if v == 'add' else None, **kw)


def meta_plain(depth, **kw):
    return dict(item='t4d', arm='hd-plain', task=f'pointer_n{NN}_K{KK}', n=NN, K=KK, cfg=f'plain_d{depth}',
                variant='plain', depth=depth, width=W, **kw)


def stage2(tasks, builds):
    """builds: list of (meta_fn, model_fn, cfg)."""
    rec = T.Recorder(REC, CODE)
    dn = done('s2')
    for meta_fn, model_fn, cfg in builds:
        keys, metas, kinds, lrs, mods = [], [], [], [], []
        for o, lr in LB.OPT_GRID:
            for s in LB.TUNE:
                if all((cfg, o, lr, st, s) in dn for st in LB.STEPS_GRID):
                    continue
                keys.append((KK, s)); kinds.append(o); lrs.append(lr)
                metas.append(meta_fn(stage='s2', opt=o, lr=lr, seed=s))
                mods.append(model_fn(s))
        if not mods:
            continue
        t0 = time.time()
        run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
        log(f'stage2 {cfg} ({len(mods)} nets) done in {time.time() - t0:.0f}s')


def pick_cfg(cfg):
    rows = [r for r in LB.read(REC) if r.get('stage') == 's2' and r['cfg'] == cfg and 'error' not in r]
    return LB.pick_recipe(LB.totals_from_rows(rows, 5000))


def best_loop():
    picks = {v: pick_cfg(loop_cfg(v)) for v in LB.VARIANTS}
    order = sorted(LB.VARIANTS, key=lambda v: (-picks[v][3], make_loop(v, 0).macs(),
                                              S.n_params(make_loop(v, 0)), LB.VARIANTS.index(v)))
    return order[0], picks, order


def pick_mode():
    v, picks, order = best_loop()
    deps = depths_for(v)
    rec = T.Recorder(REC, CODE)
    row = dict(item='t4d', stage='pick', best_variant=v, variant_order=order, plain_depths=deps,
               picks={u: dict(opt=p[0], lr=p[1], steps=p[2], val_count=p[3],
                              table=[[list(k), t] for k, t in p[4]]) for u, p in picks.items()})
    prev = [r for r in LB.read(REC) if r.get('stage') == 'pick']
    if not prev or prev[-1]['best_variant'] != v or prev[-1]['plain_depths'] != deps:
        rec.write(**row)
    for u in LB.VARIANTS:
        o, lr, st, tot, _ = picks[u]
        log(f'pick {loop_cfg(u)}: {o} lr {lr} steps {st} val {tot} of 15000')
    log(f'best loop {v}; plain depths {deps}')
    return v, picks, deps


def final_runs(tasks, which):
    rec = T.Recorder(REC, CODE)
    dn = done('final')
    jobs = []
    if which == 'loops':
        for v in LB.VARIANTS:
            o, lr, st, tot, _ = pick_cfg(loop_cfg(v))
            jobs.append((loop_cfg(v), (lambda s, v=v: make_loop(v, s)),
                         (lambda v=v, **kw: meta_loop(v, **kw)), o, lr, st, tot))
    else:
        v, picks, deps = pick_mode()
        for d in sorted(set(deps.values())):
            arms = [a for a, dd in deps.items() if dd == d]
            o, lr, st, tot, _ = pick_cfg(f'plain_d{d}')
            jobs.append((f'plain_d{d}', (lambda s, d=d: make_plain(d, s)),
                         (lambda d=d, arms=arms, **kw: meta_plain(d, arms=arms, matched_loop=loop_cfg(v), **kw)),
                         o, lr, st, tot))
    for cfg, model_fn, meta_fn, o, lr, st, tot in jobs:
        seeds = [s for s in LB.FINAL if (cfg, o, lr, st, s) not in dn]
        log(f'final {cfg}: {o} lr {lr} steps {st} (tuning val {tot} of 15000); {len(seeds)} seeds to run')
        if not seeds:
            continue
        metas = [meta_fn(stage='final', opt=o, lr=lr, seed=s, tuning_val_count=tot, tuning_val=tot / 15000)
                 for s in seeds]
        mods = [model_fn(s) for s in seeds]
        t0 = time.time()
        run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), [(KK, s) for s in seeds], tasks, st, [st],
                  read_test=True, save=True)
        log(f'final {cfg} done in {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    global REC
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['s2loop', 'pick', 's2plain', 'final'])
    ap.add_argument('--variants', default=','.join(LB.VARIANTS))
    ap.add_argument('--depths', default='auto')
    ap.add_argument('--which', default='loops', choices=['loops', 'plain'])
    ap.add_argument('--rec', default=REC)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(list(argv[1:]))
    REC = a.rec
    if a.smoke:
        LB.STEPS_GRID[:] = [20, 40]
        LB.OPT_GRID[:] = [('sgd', 0.03), ('adam', 0.003)]
        LB.FINAL[:] = [0, 1]
    C.setup(1)
    tasks = Tasks()
    if a.mode == 's2loop':
        builds = [((lambda v=v, **kw: meta_loop(v, **kw)), (lambda s, v=v: make_loop(v, s)), loop_cfg(v))
                  for v in a.variants.split(',')]
        stage2(tasks, builds)
    elif a.mode == 'pick':
        pick_mode()
    elif a.mode == 's2plain':
        if a.depths == 'auto':
            _, _, deps = pick_mode()
            depths = sorted(set(deps.values()))
        else:
            depths = [int(x) for x in a.depths.split(',')]
        builds = [((lambda d=d, **kw: meta_plain(d, **kw)), (lambda s, d=d: make_plain(d, s)), f'plain_d{d}')
                  for d in depths]
        stage2(tasks, builds)
    else:
        final_runs(tasks, a.which)
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
