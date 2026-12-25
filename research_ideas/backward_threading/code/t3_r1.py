"""T3 repair round 1 (pointer chasing, SPEC T3.1): stage 2, final seeds 0-9 and fresh seeds 10-19 under the
SPEC's own stage 1 (blocking issue B1), with the MAC-closest FLOP control for i = 1 (blocking issue B2).

Modes (from code/):
  t3_r1.py pick                 print the stage-1 picks (results/t3_pointer_r1_s1.jsonl, 20,000 steps)
  t3_r1.py stage2 --Ks 3,4,2    stage-2 grid for the 4 arms of the 20k pick           (protocol 's1-20k')
  t3_r1.py final  --Ks 3,4,2    seeds 0-9 at each arm's stage-2 pick                  (protocol 's1-20k')
  t3_r1.py fresh  --Ks 3,4      seeds 10-19, same picks, nothing re-selected          (protocol 's1-20k')
  t3_r1.py d8     --Ks 3,4,2    B2 for the ORIGINAL 5,000-step pick (results/t3_pointer.jsonl): the MAC-closest
                                plain-flop (8 layers for mlp_12_T2) with the same stage-2 grid, seeds 0-9, and
                                seeds 10-19 for K = 3, 4                                (protocol 's1-5k')
  t3_r1.py rank   --Ks 3,4      EXPLORATORY, added after the primary r1 results: HT8 for the stage-1 configurations
                                ranked 2 and 3 (loop and, if not 7 layers, its plain-param; stage 2, seeds 0-9 and
                                10-19)                                                  (protocol 's1-20k-rank')
Rows: results/t3_pointer_r1.jsonl (append-only; finished runs are skipped on restart). The 'rank' mode
(rank_extras, run_rank, two lines in main) was added after the other modes had run; nothing else changed, so
rows of the other modes carry the code identity of the file without it.

What is the same as t3_pointer.py (the code of record of the first run, imported, not changed): the task,
the training stream 70_000 + seed, the nets (`make_loop`, `common.MLP`), `run_stack`, the stack composition
(stage 2: one stack of 15 nets per arm, ordered optimiser x tuning seed; finals: one stack of the 10 seeds),
the optimiser grid and the tie rules of `pick_s1` / `pick_s2`.
What is new:
- stage-1 rows come from the 20,000-step stage 1 (t3_r1_stage1.py), as the SPEC says;
- picks use exact counts of correct val answers (round(val x 5,000), summed over the 3 tuning seeds), so equal
  means are exactly equal; tie rules as before (stage 1: fewer MACs, then the builder's order; stage 2: fewer
  steps, then the earlier optimiser in the grid). `pick` also prints the builder's float rule for comparison;
- `flop_depth`: for i >= 2 the SPEC formula 5 + (T - 1)(j - i + 1 + p), which matches MACs exactly (asserted);
  for i = 1 the depth whose MACs are closest to the loop's (ties: fewer layers), as the SPEC says. The first run
  used the formula for i = 1 too (9 layers for mlp_12_T2, +8.5% MACs; 8 layers is -3.9%).
The plain-same and plain-param controls do not depend on the loop except through their depth; they are run again
here with the same stacks, so their rows must equal the first run's bit for bit (checked in t3_analyze.py).
"""
import argparse
import os
import time

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_pointer as TP

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = TP.CODE + [os.path.abspath(__file__)]
REC = 't3_pointer_r1'
S1_REC = 't3_pointer_r1_s1'
W = 64
D_IN = 42
FRESH = list(range(10, 20))
ARMS = TP.ARMS   # sc-loop, sc-plain-same, sc-plain-param, sc-plain-flop


# ----------------------------------------------------------------------------- depths (B2)

def plain_macs_d(depth, w=W, d_in=D_IN, n_out=TP.N):
    return d_in * w + (depth - 1) * w * w + w * n_out


def flop_depth(cfg, w=W, d_in=D_IN):
    """plain-flop depth: SPEC formula for i >= 2 (exact MAC match), MAC-closest depth for i = 1."""
    v, i, j, TT = cfg
    formula = TP.L + (TT - 1) * (j - i + 1 + S.p_of(v))
    loop_m = TP.make_loop(cfg, w, 0, d_in).macs()
    if i >= 2:
        assert plain_macs_d(formula, w, d_in) == loop_m, (cfg, formula, loop_m)
        return formula, 'formula (exact MAC match, i >= 2)'
    best = min(range(1, 4 * formula + 4), key=lambda d: (abs(plain_macs_d(d, w, d_in) - loop_m), d))
    return best, f'MAC-closest for i = 1 (formula would give {formula})'


def arm_depth(arm, cfg, w=W, d_in=D_IN):
    if arm == 'sc-plain-flop':
        return flop_depth(cfg, w, d_in)[0]
    return TP.arm_depth(arm, cfg, w, d_in)   # plain-same 5; plain-param 5 + round(path / (w^2 + w))


def make_net(arm, cfg, s, w=W, d_in=D_IN):
    if arm == 'sc-loop':
        return TP.make_loop(cfg, w, s, d_in)
    d = arm_depth(arm, cfg, w, d_in)
    net = C.MLP(d_in, [w] * d, TP.N, seed=s)
    assert T.plain_macs(net) == plain_macs_d(d, w, d_in)
    return net


def arm_meta(protocol, arm, cfg, K, s1steps):
    v, i, j, TT = cfg
    meta = dict(item='pointer', protocol=protocol, arm=arm, width=W, K=K, task=f'pointer_n6_K{K}',
                matched_cfg=TP.cfg_id(cfg), pick_width=W, s1_steps=s1steps, repair='r1')
    if arm == 'sc-loop':
        meta.update(cfg=TP.cfg_id(cfg), variant=v, i=i, j=j, T=TT, p=S.p_of(v), depth=TP.L)
    else:
        d = arm_depth(arm, cfg)
        meta.update(cfg=f'plain_d{d}', variant='plain', depth=d)
        if arm == 'sc-plain-flop':
            meta.update(flop_rule=flop_depth(cfg)[1])
    return meta


# ----------------------------------------------------------------------------- selection (exact counts)

def count(val, n=5000):
    return int(round(val * n))


def stage1_table(rec_name, K, steps):
    rows = [r for r in T.read_jsonl(rec_name) if r.get('stage') == 's1' and r['width'] == W and r['K'] == K
            and r['steps'] == steps and 'error' not in r]
    by = {}
    for r in rows:
        by.setdefault(r['cfg'], {})[r['seed']] = r   # duplicates (none expected) keep the last row
    need = {TP.cfg_id(c) for c in TP.configs()}
    missing = sorted(c for c in need if c not in by or len(by[c]) < len(TP.TUNE))
    if missing:
        raise RuntimeError(f'{rec_name}: stage 1 incomplete for K {K} at {steps}: {len(missing)} configs missing')
    # (total correct over 3 seeds, -MACs, cfg) sorted descending: more correct, then fewer MACs, then the
    # builder's implicit order (reverse string order, as in t3_pointer.pick_s1)
    return sorted(((sum(count(by[c][s]['val']) for s in TP.TUNE), -by[c][TP.TUNE[0]]['macs'], c) for c in by),
                  reverse=True)


def pick_r1(K):
    tab = stage1_table(S1_REC, K, 20000)
    return TP.parse_cfg(tab[0][2]), tab


def pick_old(K):
    """The first run's 5,000-step pick, by the same exact-count rule (results/t3_pointer.jsonl)."""
    tab = stage1_table('t3_pointer', K, 5000)
    return TP.parse_cfg(tab[0][2]), tab


def pick_s2(protocol, K, arm, cfgname):
    rows = [r for r in T.read_jsonl(REC) if r.get('protocol') == protocol and r.get('stage') == 's2'
            and r['K'] == K and r['arm'] == arm and r['cfg'] == cfgname and 'error' not in r]
    by = {}
    for r in rows:
        by.setdefault((r['opt'], r['lr'], r['steps']), {})[r['seed']] = count(r['val'])
    cand = []
    for gi, (o, lr) in enumerate(TP.OPT_GRID):
        for st in TP.STEPS_GRID:
            d = by.get((o, lr, st), {})
            if len(d) < len(TP.TUNE):
                raise RuntimeError(f'stage 2 incomplete: {protocol} K {K} {arm} {cfgname} {o} {lr} {st}')
            cand.append((sum(d[s] for s in TP.TUNE), -st, -gi, o, lr, st))
    cand.sort(reverse=True)
    tot, _, _, o, lr, st = cand[0]
    return o, lr, st, tot / (5000 * len(TP.TUNE))


def done_keys():
    p = os.path.join(T.RESULTS, f'{REC}.jsonl')
    if not os.path.exists(p):
        return set()
    return {(r['protocol'], r['stage'], r['arm'], r['K'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])
            for r in T.read_jsonl(REC) if 'error' not in r}


# ----------------------------------------------------------------------------- runs

def run_stage2(rec, tasks, protocol, cfg, K, s1steps, arms):
    done = done_keys()
    for arm in arms:
        meta0 = arm_meta(protocol, arm, cfg, K, s1steps)
        keys, metas, kinds, lrs, mods = [], [], [], [], []
        for o, lr in TP.OPT_GRID:
            for s in TP.TUNE:
                if all((protocol, 's2', arm, K, meta0['cfg'], o, lr, st, s) in done for st in TP.STEPS_GRID):
                    continue
                keys.append((K, s)); kinds.append(o); lrs.append(lr)
                metas.append(dict(meta0, stage='s2', opt=o, lr=lr, seed=s))
                mods.append(make_net(arm, cfg, s))
        if not mods:
            continue
        t0 = time.time()
        TP.log(f'stage2 {protocol} K {K} {arm} {meta0["cfg"]} ({len(mods)} nets)')
        TP.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(TP.STEPS_GRID), TP.STEPS_GRID, read_test=False)
        TP.log(f'  done in {time.time() - t0:.0f}s')


def run_finals(rec, tasks, protocol, cfg, K, s1steps, arms, stage, seeds_all):
    done = done_keys()
    for arm in arms:
        meta0 = arm_meta(protocol, arm, cfg, K, s1steps)
        o, lr, st, mv = pick_s2(protocol, K, arm, meta0['cfg'])
        seeds = [s for s in seeds_all if (protocol, stage, arm, K, meta0['cfg'], o, lr, st, s) not in done]
        TP.log(f'{stage} {protocol} K {K} {arm} {meta0["cfg"]}: {o} lr {lr} steps {st} (tuning val {mv:.4f}); '
               f'{len(seeds)} seeds to run')
        if not seeds:
            continue
        metas = [dict(meta0, stage=stage, opt=o, lr=lr, seed=s, tuning_val=mv) for s in seeds]
        mods = [make_net(arm, cfg, s) for s in seeds]
        t0 = time.time()
        TP.run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), [(K, s) for s in seeds], tasks, st,
                     [st], read_test=True)
        TP.log(f'  done in {time.time() - t0:.0f}s')


def show_pick(K):
    cfg, tab = pick_r1(K)
    print(f'K = {K}: 20,000-step stage 1 pick {TP.cfg_id(cfg)}; top 8 (correct val answers of 15,000, MACs):')
    for tot, negm, c in tab[:8]:
        print(f'   {c:10s} {tot:6d}  {-negm}')
    rank = [c for _, _, c in tab].index('mlp_12_T2') + 1
    print(f'   mlp_12_T2 (the first run\'s pick) ranks {rank} with {tab[rank - 1][0]}')
    # the builder's float rule (t3_pointer.pick_s1) on the same rows
    import numpy as np
    rows = [r for r in T.read_jsonl(S1_REC) if r['K'] == K and r['steps'] == 20000]
    by = {}
    for r in rows:
        by.setdefault(r['cfg'], {})[r['seed']] = r
    ft = sorted(((np.mean([by[c][s]['val'] for s in TP.TUNE]), -by[c][TP.TUNE[0]]['macs'], c) for c in by),
                reverse=True)
    print(f'   builder float rule picks {ft[0][2]} ({"same" if ft[0][2] == TP.cfg_id(cfg) else "DIFFERENT"})')
    for arm in ARMS:
        m = arm_meta('s1-20k', arm, cfg, K, 20000)
        print(f'   {arm:15s} {m["cfg"]:10s} {m.get("flop_rule", "")}')


def rank_extras(K):
    """EXPLORATORY (added after the primary r1 results, not pre-registered): the configurations ranked 2 and 3 in
    the 20k stage 1 (ties: fewer MACs). A configuration whose seeds 0-9 / 10-19 already exist from the first run
    (mlp_12_T2) is not run again. Their plain-param control is run only if its depth differs from 7 layers (the
    first run's control, whose rows this repair reproduced bit for bit)."""
    _, tab = pick_r1(K)
    out = []
    for rank, (tot, _, cid) in enumerate(tab[1:3], start=2):
        if cid == 'mlp_12_T2':
            continue
        out.append((rank, tot, TP.parse_cfg(cid)))
    return out


def run_rank(rec, tasks, K):
    for rank, tot, cfg in rank_extras(K):
        TP.log(f'rank K {K}: stage-1 rank {rank} {TP.cfg_id(cfg)} ({tot} of 15,000)')
        arms = ['sc-loop'] + (['sc-plain-param'] if arm_depth('sc-plain-param', cfg) != 7 else [])
        run_stage2(rec, tasks, 's1-20k-rank', cfg, K, 20000, arms)
        run_finals(rec, tasks, 's1-20k-rank', cfg, K, 20000, arms, 'final', TP.FINAL)
        run_finals(rec, tasks, 's1-20k-rank', cfg, K, 20000, arms, 'fresh', FRESH)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['pick', 'stage2', 'final', 'fresh', 'd8', 'rank'])
    ap.add_argument('--Ks', default='3,4,2')
    ap.add_argument('--arms', default=','.join(ARMS))
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    Ks = [int(k) for k in a.Ks.split(',')]
    arms = a.arms.split(',')
    if a.mode == 'pick':
        for K in Ks:
            show_pick(K)
        return 0
    rec = T.Recorder(REC, CODE)
    tasks = TP.Tasks()
    for K in Ks:
        if a.mode == 'rank':
            run_rank(rec, tasks, K)
            continue
        if a.mode == 'd8':
            cfg, tab = pick_old(K)
            assert TP.cfg_id(cfg) == 'mlp_12_T2', cfg
            d, rule = flop_depth(cfg)
            TP.log(f'd8 K {K}: original pick {TP.cfg_id(cfg)}; plain-flop depth {d} ({rule})')
            run_stage2(rec, tasks, 's1-5k', cfg, K, 5000, ['sc-plain-flop'])
            run_finals(rec, tasks, 's1-5k', cfg, K, 5000, ['sc-plain-flop'], 'final', TP.FINAL)
            if K in (3, 4):
                run_finals(rec, tasks, 's1-5k', cfg, K, 5000, ['sc-plain-flop'], 'fresh', FRESH)
            continue
        cfg, _ = pick_r1(K)
        TP.log(f'{a.mode} K {K}: 20k stage-1 pick {TP.cfg_id(cfg)}')
        if a.mode == 'stage2':
            run_stage2(rec, tasks, 's1-20k', cfg, K, 20000, arms)
        elif a.mode == 'final':
            run_finals(rec, tasks, 's1-20k', cfg, K, 20000, arms, 'final', TP.FINAL)
        else:
            run_finals(rec, tasks, 's1-20k', cfg, K, 20000, arms, 'fresh', FRESH)
    TP.log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
