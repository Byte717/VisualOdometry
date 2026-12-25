"""T3 repair round 1, blocking issue B2 (secondary parts): the MAC-closest plain-flop control for i = 1 where the
first run used the SPEC formula depth.

  t3_r1_extra.py w128     pointer chasing, width 128, the first run's pick mlp_12_T2 (115,200 MACs): plain-flop
                          with 8 hidden layers (120,832 MACs, +4.9%) instead of 9 (137,216, +19.1%). Same stage-2
                          grid on the tuning seeds, then seeds 0-9, K = 3, 4, 2. Rows: results/t3_pointer_r1_w128.jsonl
  t3_r1_extra.py extrap   extrapolation, ex-plain-flop MAC-matched to the loop at T = 3 + c = 3 (49,152 MACs):
                          12 hidden layers (48,640, -1.0%) instead of 13 (52,736, +7.3%). Same stage-2 grid, then
                          seeds 0-9 tested at K = 1..6. Rows: results/t3_extrap_r1.jsonl
Everything else is the first run's code (t3_pointer.run_stack, t3_extrap.run_stack, data, streams, stacks of
15 nets in stage 2 and 10 in the finals). Picks use exact counts (t3_r1.count), ties as in t3_r1.pick_s2.

Usage (from code/): t3_r1_extra.py w128 | extrap
"""
import os
import time

import tcommon as T
from tcommon import C
import t3_pointer as TP
import t3_extrap as E
import t3_r1 as R

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = R.CODE + [os.path.join(HERE, 't3_extrap.py'), os.path.abspath(__file__)]


def pick(rows, arm, cfgname):
    by = {}
    for r in rows:
        if r['stage'] == 's2' and r['arm'] == arm and r['cfg'] == cfgname and 'error' not in r:
            by.setdefault((r['opt'], r['lr'], r['steps']), {})[r['seed']] = R.count(r['val'], 5000 if 'K' in r else 6000)
    cand = []
    for gi, (o, lr) in enumerate(TP.OPT_GRID):
        for st in TP.STEPS_GRID:
            d = by.get((o, lr, st), {})
            if len(d) < len(TP.TUNE):
                raise RuntimeError(f'stage 2 incomplete {arm} {cfgname} {o} {lr} {st}')
            cand.append((sum(d.values()), -st, -gi, o, lr, st))
    cand.sort(reverse=True)
    return cand[0][3], cand[0][4], cand[0][5], cand[0][0]


def read(name):
    p = os.path.join(T.RESULTS, f'{name}.jsonl')
    return T.read_jsonl(name) if os.path.exists(p) else []


def w128():
    name = 't3_pointer_r1_w128'
    rec = T.Recorder(name, CODE)
    tasks = TP.Tasks()
    w, d_in = 128, 42
    cfg = TP.parse_cfg('mlp_12_T2')
    d, rule = R.flop_depth(cfg, w, d_in)
    assert d == 8, d
    for K in (3, 4, 2):
        meta0 = dict(item='pointer', protocol='s1-5k-w128', arm='sc-plain-flop', width=w, K=K, task=f'pointer_n6_K{K}',
                     matched_cfg='mlp_12_T2', pick_width=64, s1_steps=5000, cfg=f'plain_d{d}', variant='plain', depth=d,
                     flop_rule=rule, repair='r1')
        rows = read(name)
        if not any(r['stage'] == 's2' and r['K'] == K for r in rows):
            keys, metas, kinds, lrs, mods = [], [], [], [], []
            for o, lr in TP.OPT_GRID:
                for s in TP.TUNE:
                    keys.append((K, s)); kinds.append(o); lrs.append(lr)
                    metas.append(dict(meta0, stage='s2', opt=o, lr=lr, seed=s))
                    mods.append(C.MLP(d_in, [w] * d, TP.N, seed=s))
            t0 = time.time()
            TP.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(TP.STEPS_GRID), TP.STEPS_GRID, read_test=False)
            TP.log(f'w128 stage 2 K {K} plain_d{d}: {time.time() - t0:.0f}s')
            rows = read(name)
        o, lr, st, tot = pick([r for r in rows if r['K'] == K], 'sc-plain-flop', f'plain_d{d}')
        if any(r['stage'] == 'final' and r['K'] == K for r in rows):
            continue
        metas = [dict(meta0, stage='final', opt=o, lr=lr, seed=s, tuning_val=tot / 15000) for s in TP.FINAL]
        mods = [C.MLP(d_in, [w] * d, TP.N, seed=s) for s in TP.FINAL]
        t0 = time.time()
        TP.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, [(K, s) for s in TP.FINAL], tasks, st, [st], read_test=True)
        TP.log(f'w128 final K {K} plain_d{d} {o} {lr} {st}: {time.time() - t0:.0f}s')


def extrap():
    name = 't3_extrap_r1'
    rec = T.Recorder(name, CODE)
    data = E.Data()
    d_in = data(TP.TUNE[0])['P']['d_in']
    v, i, j, c, _ = E.pick_s1()          # the first run's extrapolation pick (mlp_12, c = 0), from results/t3_extrap.jsonl
    loop_m = E.make_loop(v, i, j, 3 + c, 0, d_in).macs()
    d = min(range(1, 40), key=lambda k: (abs(R.plain_macs_d(k, E.W, d_in) - loop_m), k))
    formula = E.plain_depth('ex-plain-flop', v, i, j, c, d_in)
    TP.log(f'extrap: pick {E.cid(v, i, j)} c={c}; loop MACs at T = {3 + c}: {loop_m}; MAC-closest depth {d} '
           f'({R.plain_macs_d(d, E.W, d_in)}); formula depth {formula} ({R.plain_macs_d(formula, E.W, d_in)})')
    mt0 = dict(item='extrap', arm='ex-plain-flop', width=E.W, c=c, matched_cfg=E.cid(v, i, j), cfg=f'plain_d{d}',
               variant='plain', depth=d, protocol='r1-flop-closest',
               flop_rule=f'MAC-closest to T = 3 + c for i = 1 (formula would give {formula})', repair='r1')
    rows = read(name)
    if not any(r['stage'] == 's2' for r in rows):
        metas, mods, kinds, lrs = [], [], [], []
        for o, lr in TP.OPT_GRID:
            for s in TP.TUNE:
                metas.append(dict(mt0, stage='s2', opt=o, lr=lr, seed=s))
                mods.append(C.MLP(d_in, [E.W] * d, E.N, seed=s))
                kinds.append(o); lrs.append(lr)
        t0 = time.time()
        E.run_stack(rec, metas, mods, kinds, lrs, data, max(TP.STEPS_GRID), TP.STEPS_GRID, read_test=False)
        TP.log(f'extrap stage 2 plain_d{d}: {time.time() - t0:.0f}s')
        rows = read(name)
    o, lr, st, tot = pick(rows, 'ex-plain-flop', f'plain_d{d}')
    if any(r['stage'] == 'final' for r in rows):
        return
    metas = [dict(mt0, stage='final', opt=o, lr=lr, seed=s, tuning_val=tot / 18000) for s in TP.FINAL]
    mods = [C.MLP(d_in, [E.W] * d, E.N, seed=s) for s in TP.FINAL]
    t0 = time.time()
    E.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, data, st, [st], read_test=True)
    TP.log(f'extrap final plain_d{d} {o} {lr} {st}: {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argv[1] == 'w128':
        w128()
    elif argv[1] == 'extrap':
        extrap()
    else:
        raise SystemExit('mode: w128 | extrap')
    TP.log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
