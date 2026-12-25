"""Reviewer extra tests (T3 round 1, labelled; not part of the builder's pre-registered runs).

X1 follow-up: HT8 under the SPEC's own stage 1 (Adam 0.001 / 20,000 steps; rows from s1_20k.py).
    pick   : per K in {3, 4}, the stage-1 pick at 20,000 steps (max mean val over seeds 100-102, exact counts;
             ties -> fewer MACs), with the top of the ranking.
    s2 K   : the SPEC's stage-2 grid (5 optimisers x {5000, 20000} steps, seeds 100-102, val) for that pick
             (sc-loop) and, if its plain-param depth differs from the builder's 7 layers, for that control too.
    final K: seeds 0-9 (primary protocol) and 10-19 (confirmation) at the stage-2 picks; HT8 is then
             loop(new pick) - plain-param, paired with the builder's plain-param rows when the control is the
             same 7-layer net (same init, same stream: identical runs).
X2: the MAC-closest FLOP control for the i = 1 pick mlp_12_T2 (8 hidden layers, 31,744 MACs, -3.9%; the
    builder used 9 layers, +8.5%). d8 K: stage-2 grid on the tuning seeds, then seeds 0-9 and 10-19.
All training uses the builder's code (t3_pointer.run_stack, make_loop, C.MLP) and stream 70_000 + s.
Rows: verify/T3_r1/extra_<part>.jsonl.  Usage (from this folder):
  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python extra.py pick
  ... extra.py s2 3 | final 3 | d8 3
"""
import os
import time

import numpy as np

import vrec
from vrec import T, C
import t3_pointer as TP

W = 64
CODE = [os.path.abspath(__file__), os.path.join(vrec.HERE, 'vrec.py')] + TP.CODE
ORDER = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]


def s1_rows():
    return vrec.mine('s1_20k_shard0') + vrec.mine('s1_20k_shard1')


def pick20k(K, verbose=True):
    rows = [r for r in s1_rows() if r['K'] == K and r['steps'] == 20000 and 'error' not in r]
    by = {}
    for r in rows:
        by.setdefault(r['cfg'], {})[r['seed']] = r
    full = {c: d for c, d in by.items() if len(d) == 3}
    tab = sorted(((sum(int(round(x['val'] * 5000)) for x in d.values()), -d[100]['macs'], c) for c, d in full.items()),
                 reverse=True)
    if verbose:
        print(f'K = {K}: {len(full)} of 128 configurations complete at 20,000 steps')
        for tot, negm, c in tab[:12]:
            print(f'   {c:10s} {tot} / 15000 = {tot / 150:.3f}%  MACs {-negm}')
        m12 = [x for x in tab if x[2] == 'mlp_12_T2']
        if m12:
            print(f'   mlp_12_T2 rank {tab.index(m12[0]) + 1}: {m12[0][0]} / 15000')
        nd = sum(r['diverged'] for r in rows)
        print(f'   diverged rows at 20,000 steps: {nd}')
    return TP.parse_cfg(tab[0][2]), tab


def plain_param_depth(cfg):
    return TP.arm_depth('sc-plain-param', cfg, W, 42)


def stage2(rec, K, arm, cfg, depth=None, tag=''):
    tasks = TP.Tasks()
    if depth is None:
        meta0 = TP.arm_meta(arm, cfg, W, 42, K, W, 20000)
        make = lambda s: TP.make_net(arm, cfg, W, s, 42)
    else:
        meta0 = dict(item='pointer', arm=arm, width=W, K=K, task=f'pointer_n6_K{K}', matched_cfg=TP.cfg_id(cfg),
                     cfg=f'plain_d{depth}', variant='plain', depth=depth)
        make = lambda s: C.MLP(42, [W] * depth, 6, seed=s)
    keys, metas, kinds, lrs, mods = [], [], [], [], []
    for o, lr in TP.OPT_GRID:
        for s in TP.TUNE:
            keys.append((K, s)); kinds.append(o); lrs.append(lr)
            metas.append(dict(meta0, stage='s2' + tag, opt=o, lr=lr, seed=s))
            mods.append(make(s))
    t0 = time.time()
    TP.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, 20000, TP.STEPS_GRID, read_test=False)
    TP.log(f'stage 2{tag} K {K} {arm} {meta0["cfg"]}: {time.time() - t0:.0f}s')
    return meta0


def pick_s2(rows, K, cfgname, tag=''):
    by = {}
    for r in rows:
        if r['stage'] == 's2' + tag and r['K'] == K and r['cfg'] == cfgname:
            by.setdefault((r['opt'], r['lr'], r['steps']), {})[r['seed']] = int(round(r['val'] * 5000))
    cand = sorted(((sum(d.values()), -k[2], -ORDER.index(k[:2]), k) for k, d in by.items() if len(d) == 3), reverse=True)
    assert len(cand) == 10
    return cand[0][3], cand[0][0] / 150


def finals(rec, K, meta0, make, recipe, seeds, stage):
    tasks = TP.Tasks()
    o, lr, st = recipe
    metas = [dict(meta0, stage=stage, opt=o, lr=lr, seed=s) for s in seeds]
    mods = [make(s) for s in seeds]
    t0 = time.time()
    TP.run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), [(K, s) for s in seeds], tasks, st, [st], True)
    TP.log(f'{stage} K {K} {meta0["cfg"]} {recipe}: {time.time() - t0:.0f}s')


def mark(c):
    return 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')


def report(K, rows, cfgname, against):
    """Paired test differences of `cfgname` rows against the builder's rows of other arms."""
    b = vrec.builder('t3_pointer') + vrec.builder('t3_pointer_fresh')
    for stage, seeds in (('final', range(10)), ('fresh', range(10, 20))):
        mine = {r['seed']: r for r in rows if r['stage'] == stage + '-x' and r['K'] == K and r['cfg'] == cfgname}
        if len(mine) < len(seeds):
            continue
        x = 100 * np.array([mine[s]['test'] for s in seeds])
        print(f'  {cfgname} K {K} {stage} seeds {seeds[0]}-{seeds[-1]}: test {x.mean():.2f} +- {x.std(ddof=1):.2f}')
        for arm in against:
            o = {r['seed']: r for r in b if r['stage'] == stage and r['width'] == W and r['K'] == K and r['arm'] == arm}
            d = [100 * (mine[s]['test'] - o[s]['test']) for s in seeds]
            c = C.paired_ci(d)
            print(f'    {cfgname} - {arm} ({o[seeds[0]]["cfg"]}): {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] '
                  f'{c["wins"]}/{c["n"]} -> {mark(c)}')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part = argv[1]
    if part == 'pick':
        for K in (3, 4):
            cfg, _ = pick20k(K)
            print(f'   pick: {TP.cfg_id(cfg)}; its plain-param depth {plain_param_depth(cfg)}')
        return 0
    K = int(argv[2])
    if part == 's2':
        rec = vrec.VRec(f'extra_s2_K{K}', CODE)
        cfg, _ = pick20k(K)
        stage2(rec, K, 'sc-loop', cfg, tag='-x')
        if plain_param_depth(cfg) != 7:
            stage2(rec, K, 'sc-plain-param', cfg, depth=plain_param_depth(cfg), tag='-x')
        return 0
    if part == 'final':
        rec = vrec.VRec(f'extra_final_K{K}', CODE)
        cfg, _ = pick20k(K)
        cid = TP.cfg_id(cfg)
        s2rows = vrec.mine(f'extra_s2_K{K}')
        recipe, v = pick_s2(s2rows, K, cid, tag='-x')
        print(f'K {K}: 20k stage-1 pick {cid}; stage-2 pick {recipe} (val {v:.2f})')
        meta0 = dict(TP.arm_meta('sc-loop', cfg, W, 42, K, W, 20000), tuning_val=v)
        for stage, seeds in (('final-x', list(range(10))), ('fresh-x', list(range(10, 20)))):
            done = {r['seed'] for r in vrec.mine(f'extra_final_K{K}') if r['stage'] == stage and r['cfg'] == cid}
            todo = [s for s in seeds if s not in done]
            if todo:
                finals(rec, K, meta0, lambda s: TP.make_loop(cfg, W, s, 42), recipe, todo, stage)
        d = plain_param_depth(cfg)
        if d != 7:
            rp, vp = pick_s2(s2rows, K, f'plain_d{d}', tag='-x')
            m0 = dict(item='pointer', arm='sc-plain-param', width=W, K=K, matched_cfg=cid, cfg=f'plain_d{d}',
                      variant='plain', depth=d, tuning_val=vp)
            for stage, seeds in (('final-x', list(range(10))), ('fresh-x', list(range(10, 20)))):
                finals(rec, K, m0, lambda s: C.MLP(42, [W] * d, 6, seed=s), rp, seeds, stage)
        rows = vrec.mine(f'extra_final_K{K}')
        report(K, rows, cid, ['sc-plain-param', 'sc-plain-same', 'sc-loop'])
        return 0
    if part == 'd8':
        rec = vrec.VRec(f'extra_d8_K{K}', CODE)
        cfg = TP.parse_cfg('mlp_12_T2')
        rows = vrec.mine(f'extra_d8_K{K}')
        if not any(r['stage'] == 's2-x' for r in rows):
            stage2(rec, K, 'sc-plain-flop-d8', cfg, depth=8, tag='-x')
            rows = vrec.mine(f'extra_d8_K{K}')
        recipe, v = pick_s2(rows, K, 'plain_d8', tag='-x')
        print(f'd8 K {K}: stage-2 pick {recipe} (val {v:.2f})')
        m0 = dict(item='pointer', arm='sc-plain-flop-d8', width=W, K=K, matched_cfg='mlp_12_T2', cfg='plain_d8',
                  variant='plain', depth=8, tuning_val=v)
        for stage, seeds in (('final-x', list(range(10))), ('fresh-x', list(range(10, 20)))):
            if not any(r['stage'] == stage for r in rows):
                finals(rec, K, m0, lambda s: C.MLP(42, [W] * 8, 6, seed=s), recipe, seeds, stage)
        rows = vrec.mine(f'extra_d8_K{K}')
        b = vrec.builder('t3_pointer') + vrec.builder('t3_pointer_fresh')
        for stage, seeds in (('final', range(10)), ('fresh', range(10, 20))):
            mine = {r['seed']: r for r in rows if r['stage'] == stage + '-x'}
            x = 100 * np.array([mine[s]['test'] for s in seeds])
            print(f'  plain_d8 K {K} {stage}: test {x.mean():.2f} +- {x.std(ddof=1):.2f}')
            for arm in ('sc-loop', 'sc-plain-flop', 'sc-plain-param'):
                o = {r['seed']: r for r in b if r['stage'] == stage and r['width'] == W and r['K'] == K and r['arm'] == arm}
                dd = [100 * (o[s]['test'] - mine[s]['test']) for s in seeds]
                c = C.paired_ci(dd)
                print(f'    {arm} ({o[seeds[0]]["cfg"]}) - plain_d8: {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] '
                      f'{c["wins"]}/{c["n"]} -> {mark(c)}')
        return 0
    raise SystemExit('unknown part')


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
