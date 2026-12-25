"""Review T4cd round 1: bit-for-bit reruns with the builder's own code (imported, not copied), rows written only to
verify/T4cd_r1/. The stacks are rebuilt in exactly the builder's composition and order (stacked training rounding
depends on the stack), so every rerun row should equal the builder's row exactly.

Usage (from this folder):  rerun_repro.py <mode> [args]
  c_check                 T4c built-in check: T3's ex-loop mlp_12, SGD 0.01 / 5,000, seeds 0-9 (one 10-net stack)
  c_s2 rep,add,lin,mlp    T4c stage 2 (15-net stack per variant: OPT_GRID x tuning seeds, 20,000 steps, ckpt 5,000)
  c_final rep,add,...     T4c finals at the recipe recorded in the builder's final rows (10-net stack, seeds 0-9)
  c_shared rep,add,lin    T4c robustness runs at SGD 0.01 / 5,000 (10-net stack)
  c_neartie v:o:lr:st,..  T4c near-tie runs (10-net stack, seeds 0-9)
  d_s2 cfg,cfg            T4d stage 2 (cfg = rep_23_T6 ... or plain_dN)
  d_final cfg,cfg         T4d finals at the builder's recorded final recipe (10-net stack, seeds 0-9)
  d_fresh cfg,cfg         T4d post-hoc fresh seeds 10-19 (one stack per cfg)
Rows: verify/T4cd_r1/rerun_<mode>.jsonl. No nets are saved (save=False everywhere).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402

from tcommon import C  # noqa: E402
import t3_extrap as E  # noqa: E402
import t4cd_lib as LB  # noqa: E402
import t4cd_extrap as X  # noqa: E402
import t4cd_hard as H  # noqa: E402

CODE = X.CODE + H.CODE + [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py')]


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def c_check(rec, data):
    d_in = data(0)['P']['d_in']
    metas = [X.meta('check-t3', 'mlp', 1, 2, stage='final', opt='sgd', lr=0.01, seed=s) for s in LB.FINAL]
    mods = [E.make_loop('mlp', 1, 2, 3, s, d_in) for s in LB.FINAL]
    X.run_stack(rec, metas, mods, ['sgd'] * 10, [0.01] * 10, data, 5000, [5000], read_test=True, save=False)


def c_s2(rec, data, variants):
    d_in = data(LB.TUNE[0])['P']['d_in']
    i, j = X.PAIR
    for v in variants:
        metas, mods, kinds, lrs = [], [], [], []
        for o, lr in LB.OPT_GRID:
            for s in LB.TUNE:
                metas.append(X.meta('s2', v, i, j, stage='s2', opt=o, lr=lr, seed=s))
                mods.append(E.make_loop(v, i, j, 3, s, d_in))
                kinds.append(o); lrs.append(lr)
        t0 = time.time()
        X.run_stack(rec, metas, mods, kinds, lrs, data, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
        log(f'c_s2 {v} done in {time.time() - t0:.0f}s')


def builder_recipe(name, pred):
    rows = [r for r in V.builder(name) if pred(r)]
    keys = {(r['opt'], r['lr'], r['steps']) for r in rows}
    assert len(keys) == 1, keys
    return keys.pop()


def c_final(rec, data, variants, protocol, recipe=None):
    d_in = data(0)['P']['d_in']
    i, j = X.PAIR
    for v in variants:
        if recipe is None:
            o, lr, st = builder_recipe('t4cd_extrap', lambda r: r['protocol'] == protocol and r['variant'] == v)
        else:
            o, lr, st = recipe
        metas = [X.meta(protocol, v, i, j, stage='final', opt=o, lr=lr, seed=s) for s in LB.FINAL]
        mods = [E.make_loop(v, i, j, 3, s, d_in) for s in LB.FINAL]
        t0 = time.time()
        X.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, data, st, [st], read_test=True, save=False)
        log(f'c_final {protocol} {v} {o} {lr} {st} done in {time.time() - t0:.0f}s')


def d_build(cfg):
    if cfg.startswith('plain_d'):
        d = int(cfg[len('plain_d'):])
        return (lambda s: H.make_plain(d, s)), (lambda **kw: H.meta_plain(d, **kw))
    v = cfg.split('_')[0]
    return (lambda s: H.make_loop(v, s)), (lambda **kw: H.meta_loop(v, **kw))


def d_s2(rec, tasks, cfgs):
    for cfg in cfgs:
        model_fn, meta_fn = d_build(cfg)
        keys, metas, kinds, lrs, mods = [], [], [], [], []
        for o, lr in LB.OPT_GRID:
            for s in LB.TUNE:
                keys.append((H.KK, s)); kinds.append(o); lrs.append(lr)
                metas.append(meta_fn(stage='s2', opt=o, lr=lr, seed=s))
                mods.append(model_fn(s))
        t0 = time.time()
        H.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
        log(f'd_s2 {cfg} done in {time.time() - t0:.0f}s')


def d_final(rec, tasks, cfgs, seeds, stage, recipe_from='final'):
    for cfg in cfgs:
        o, lr, st = builder_recipe('t4cd_hard', lambda r: r.get('stage') == recipe_from and r['cfg'] == cfg)
        model_fn, meta_fn = d_build(cfg)
        metas = [meta_fn(stage=stage, opt=o, lr=lr, seed=s) for s in seeds]
        mods = [model_fn(s) for s in seeds]
        t0 = time.time()
        H.run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), [(H.KK, s) for s in seeds], tasks, st,
                    [st], read_test=True, save=False)
        log(f'd_final {stage} {cfg} {o} {lr} {st} done in {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    mode = argv[1]
    arg = argv[2] if argc > 2 else ''
    rec = V.VRec(f'rerun_{mode}', CODE)
    data, tasks = X.Data(), H.Tasks()
    if mode == 'c_check':
        c_check(rec, data)
    elif mode == 'c_s2':
        c_s2(rec, data, arg.split(','))
    elif mode == 'c_final':
        c_final(rec, data, arg.split(','), 'final')
    elif mode == 'c_shared':
        c_final(rec, data, arg.split(','), 'shared')
    elif mode == 'c_neartie':
        for item in arg.split(','):
            v, o, lr, st = item.split(':')
            c_final(rec, data, [v], 'neartie', recipe=(o, float(lr), int(st)))
    elif mode == 'd_s2':
        d_s2(rec, tasks, arg.split(','))
    elif mode == 'd_final':
        d_final(rec, tasks, arg.split(','), LB.FINAL, 'final')
    elif mode == 'd_fresh':
        d_final(rec, tasks, arg.split(','), list(range(10, 20)), 'fresh')
    else:
        raise SystemExit('unknown mode')
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
