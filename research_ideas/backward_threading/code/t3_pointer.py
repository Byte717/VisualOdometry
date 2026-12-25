"""T3 item 1 (SPEC.md section T3.1): pointer chasing, looped nets from scratch vs plain controls.

Usage (from code/):
  t3_pointer.py stage1 --width 64 --steps 20000 --shard 0 --nshards 2
  t3_pointer.py stage2 --width 64 --Ks 2,3,4 [--s1steps 20000] [--pick-width 64]
  t3_pointer.py final  --width 64 --Ks 2,3,4
Rows go to results/t3_pointer.jsonl (append-only; finished runs are skipped on restart).

Task: tcommon.pointer_task(n=6, K, seed=s): fixed val / test sets (5000 each); training batches of 128
drawn fresh every step from P['sampler'](128, gen), gen = torch.Generator().manual_seed(70_000 + s)
(the same stream for every arm with the same seed and K).
Arms: sc-loop (tcommon.Looped on a fresh common.MLP(d_in, [w]*5, 6, seed=s); add alpha0 = 1; lin / mlp
zero path), sc-plain-same (5 hidden layers), sc-plain-param (5 + round(path params / (w^2 + w))),
sc-plain-flop (5 + (T - 1)(j - i + 1 + p)). Optimiser grid {SGD mom 0.9 lr 0.01, 0.03, 0.1; Adam lr 0.001,
0.003} x steps {5000, 20000}; stage 1 at Adam 0.001.
"""
import argparse
import os
import time
import traceback

import numpy as np
import torch

import tcommon as T
from tcommon import C
import t3_stack as S

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = [os.path.join(HERE, 'tcommon.py'), os.path.join(T.PG_CODE, 'common.py'),
        os.path.join(HERE, 't3_stack.py'), os.path.abspath(__file__)]
REC = 't3_pointer'
TUNE = [100, 101, 102]
FINAL = list(range(10))
OPT_GRID = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
STEPS_GRID = [5000, 20000]
L = 5
BATCH = 128
N = 6
ARMS = ['sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop']


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def configs():
    out = []
    for v in ('rep', 'add', 'lin', 'mlp'):
        lo = 2 if v in ('rep', 'add') else 1
        for i in range(lo, L + 1):
            for j in range(i + 1, L + 1):
                for TT in (2, 3, 4, 5):
                    out.append((v, i, j, TT))
    return out


def cfg_id(cfg):
    v, i, j, TT = cfg
    return f'{v}_{i}{j}_T{TT}'


def parse_cfg(cid):
    v, ij, t = cid.split('_')
    return (v, int(ij[0]), int(ij[1]), int(t[1:]))


def make_loop(cfg, w, s, d_in):
    v, i, j, TT = cfg
    base = C.MLP(d_in, [w] * L, N, seed=s)
    return T.Looped(base, i, j, TT, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)


def path_params(cfg, w, d_in):
    return sum(p.numel() for p in make_loop(cfg, w, 0, d_in).path_parameters())


def arm_depth(arm, cfg, w, d_in):
    if arm == 'sc-plain-same':
        return L
    v, i, j, TT = cfg
    if arm == 'sc-plain-param':
        return L + int(round(path_params(cfg, w, d_in) / (w * w + w)))
    if arm == 'sc-plain-flop':
        return L + (TT - 1) * (j - i + 1 + S.p_of(v))
    raise ValueError(arm)


def make_net(arm, cfg, w, s, d_in):
    if arm == 'sc-loop':
        return make_loop(cfg, w, s, d_in)
    return C.MLP(d_in, [w] * arm_depth(arm, cfg, w, d_in), N, seed=s)


class Tasks:
    def __init__(self):
        self.c = {}

    def __call__(self, K, s):
        if (K, s) not in self.c:
            self.c[(K, s)] = T.pointer_task(n=N, K=K, seed=s)
        return self.c[(K, s)]


def batch_fn(keys, tasks):
    uniq = sorted(set(keys))
    gens = {k: torch.Generator().manual_seed(70_000 + k[1]) for k in uniq}
    pos = [uniq.index(k) for k in keys]

    def bf(step):
        XY = [tasks(*k)['sampler'](BATCH, gens[k]) for k in uniq]
        return (torch.stack([XY[q][0] for q in pos]), torch.stack([XY[q][1] for q in pos]))
    return bf


def run_stack(rec, metas, mods, kinds, lrs, keys, tasks, steps, ckpts, read_test):
    """metas[g]: row fields of net g; keys[g] = (K, seed)."""
    bf = batch_fn(keys, tasks)

    def on_ckpt(step, St, bad, el):
        md = St.max_diff([tasks(*k)['Xva'][:256] for k in keys])
        for g, (meta, m, k) in enumerate(zip(metas, mods, keys)):
            P = tasks(*k)
            vmaj, tmaj = S.majority_rate(P['yva']), S.majority_rate(P['yte'])
            va, vl, fin = S.score(m, P['Xva'], P['yva'], N, vmaj)
            macs = S.macs_of(m)
            row = dict(meta, steps=step, from_checkpoint=(step != steps), val=va, val_loss=vl,
                       val_majority=vmaj, test_majority=tmaj, diverged=bool(bad[g]) or not fin,
                       finite=fin, check_maxdiff=md, params=S.n_params(m), macs=macs,
                       train_macs=3 * macs * BATCH * step, batch=BATCH, elapsed_s=round(el, 1))
            if read_test and step == steps:
                te, tl, fin2 = S.score(m, P['Xte'], P['yte'], N, tmaj)
                row.update(test=te, test_loss=tl, finite_test=fin2)
            rec.write(**row)
    try:
        S.train_stack(mods, kinds, lrs, bf, steps, set(ckpts), on_ckpt, N, log=log, log_every=5000)
    except Exception as e:  # record the failure for every net of the stack
        log('ERROR ' + repr(e))
        traceback.print_exc()
        for meta in metas:
            rec.write(**dict(meta, steps=steps, error=repr(e)))


def done_keys(stage):
    path = os.path.join(T.RESULTS, f'{REC}.jsonl')
    if not os.path.exists(path):
        return set()
    out = set()
    for r in T.read_jsonl(REC):
        if r.get('stage') == stage and 'error' not in r:
            out.add((r['arm'], r['width'], r['K'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']))
    return out


# ----------------------------------------------------------------------------- stage 1

def stage1(w, steps, shard, nshards):
    rec = T.Recorder(REC, CODE)
    tasks = Tasks()
    d_in = tasks(2, TUNE[0])['d_in']
    cfgs = sorted(configs(), key=lambda c: -make_loop(c, w, 0, d_in).macs())
    mine = cfgs[shard::nshards]
    done = done_keys('s1')
    ckpts = sorted({5000, steps}) if steps > 5000 else [steps]
    log(f'stage1 width {w} steps {steps} shard {shard}/{nshards}: {len(mine)} configs')
    for n, cfg in enumerate(mine):
        cid = cfg_id(cfg)
        keys = [(K, s) for K in (2, 3, 4) for s in TUNE]
        if all(('sc-loop', w, K, cid, 'adam', 0.001, steps, s) in done for K, s in keys):
            continue
        t0 = time.time()
        mods = [make_loop(cfg, w, s, d_in) for K, s in keys]
        v, i, j, TT = cfg
        metas = [dict(item='pointer', stage='s1', arm='sc-loop', width=w, K=K, cfg=cid, variant=v, i=i,
                      j=j, T=TT, p=S.p_of(v), depth=L, opt='adam', lr=0.001, seed=s, task=f'pointer_n6_K{K}')
                 for K, s in keys]
        run_stack(rec, metas, mods, ['adam'] * len(keys), [0.001] * len(keys), keys, tasks, steps, ckpts,
                  read_test=False)
        log(f'[{n + 1}/{len(mine)}] {cid} done in {time.time() - t0:.0f}s')
    log('stage1 finished')


# ----------------------------------------------------------------------------- selection

def pick_s1(w, K, s1steps):
    rows = [r for r in T.read_jsonl(REC) if r.get('stage') == 's1' and r['width'] == w and r['K'] == K
            and r['steps'] == s1steps and 'error' not in r]
    by = {}
    for r in rows:
        by.setdefault(r['cfg'], {})[r['seed']] = r
    need = {cfg_id(c) for c in configs()}
    missing = [c for c in need if c not in by or len(by[c]) < len(TUNE)]
    if missing:
        raise RuntimeError(f'stage 1 incomplete for width {w} K {K}: {len(missing)} configs missing')
    table = sorted(((np.mean([by[c][s]['val'] for s in TUNE]), -by[c][TUNE[0]]['macs'], c) for c in by),
                   reverse=True)
    best = table[0]
    return parse_cfg(best[2]), float(best[0]), table


def pick_s2(w, K, arm, pick_cfg):
    rows = [r for r in T.read_jsonl(REC) if r.get('stage') == 's2' and r['width'] == w and r['K'] == K
            and r['arm'] == arm and r['matched_cfg'] == pick_cfg and 'error' not in r]
    by = {}
    for r in rows:
        by.setdefault((r['opt'], r['lr'], r['steps']), {})[r['seed']] = r['val']
    cand = []
    for gi, (o, lr) in enumerate(OPT_GRID):
        for st in STEPS_GRID:
            d = by.get((o, lr, st), {})
            if len(d) < len(TUNE):
                raise RuntimeError(f'stage 2 incomplete: {w} {K} {arm} {o} {lr} {st}')
            cand.append((np.mean([d[s] for s in TUNE]), -st, -gi, o, lr, st))
    cand.sort(reverse=True)
    m, _, _, o, lr, st = cand[0]
    return o, lr, st, float(m)


# ----------------------------------------------------------------------------- stage 2 and final

def arm_meta(arm, cfg, w, d_in, K, pick_w, s1steps):
    v, i, j, TT = cfg
    meta = dict(item='pointer', arm=arm, width=w, K=K, task=f'pointer_n6_K{K}', matched_cfg=cfg_id(cfg),
                pick_width=pick_w, s1_steps=s1steps)
    if arm == 'sc-loop':
        meta.update(cfg=cfg_id(cfg), variant=v, i=i, j=j, T=TT, p=S.p_of(v), depth=L)
    else:
        meta.update(cfg=f'plain_d{arm_depth(arm, cfg, w, d_in)}', variant='plain',
                    depth=arm_depth(arm, cfg, w, d_in))
    return meta


def stage2(w, Ks, s1steps, pick_w, arms):
    rec = T.Recorder(REC, CODE)
    tasks = Tasks()
    d_in = tasks(2, TUNE[0])['d_in']
    for K in Ks:
        cfg, best, _ = pick_s1(pick_w, K, s1steps)
        log(f'stage2 width {w} K {K}: stage-1 pick (width {pick_w}) {cfg_id(cfg)} mean val {best:.4f}')
        done = done_keys('s2')
        for arm in arms:
            meta0 = arm_meta(arm, cfg, w, d_in, K, pick_w, s1steps)
            keys, metas, kinds, lrs, mods = [], [], [], [], []
            for o, lr in OPT_GRID:
                for s in TUNE:
                    if all((arm, w, K, meta0['cfg'], o, lr, st, s) in done for st in STEPS_GRID):
                        continue
                    keys.append((K, s)); kinds.append(o); lrs.append(lr)
                    metas.append(dict(meta0, stage='s2', opt=o, lr=lr, seed=s))
                    mods.append(make_net(arm, cfg, w, s, d_in))
            if not mods:
                continue
            t0 = time.time()
            run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(STEPS_GRID), STEPS_GRID, read_test=False)
            log(f'  stage2 K {K} {arm} ({len(mods)} nets) done in {time.time() - t0:.0f}s')


def final(w, Ks, s1steps, pick_w, arms):
    rec = T.Recorder(REC, CODE)
    tasks = Tasks()
    d_in = tasks(2, TUNE[0])['d_in']
    for K in Ks:
        cfg, _, _ = pick_s1(pick_w, K, s1steps)
        done = done_keys('final')
        for arm in arms:
            o, lr, st, mv = pick_s2(w, K, arm, cfg_id(cfg))
            meta0 = arm_meta(arm, cfg, w, d_in, K, pick_w, s1steps)
            log(f'final width {w} K {K} {arm} {meta0["cfg"]}: {o} lr {lr} steps {st} (tuning val {mv:.4f})')
            seeds = [s for s in FINAL if (arm, w, K, meta0['cfg'], o, lr, st, s) not in done]
            if not seeds:
                continue
            keys = [(K, s) for s in seeds]
            metas = [dict(meta0, stage='final', opt=o, lr=lr, seed=s, tuning_val=mv) for s in seeds]
            mods = [make_net(arm, cfg, w, s, d_in) for s in seeds]
            t0 = time.time()
            run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), keys, tasks, st, [st],
                      read_test=True)
            log(f'  final K {K} {arm} done in {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    global REC
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['stage1', 'stage2', 'final', 'list'])
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--s1steps', type=int, default=20000)
    ap.add_argument('--pick-width', type=int, default=None)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--Ks', default='2,3,4')
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--rec', default='t3_pointer', help='record name (smoke tests use t3_smoke_*)')
    a = ap.parse_args(list(argv[1:]))
    REC = a.rec
    C.setup(1)
    Ks = [int(k) for k in a.Ks.split(',')]
    arms = a.arms.split(',')
    pick_w = a.pick_width or a.width
    if a.mode == 'list':
        print(len(configs()), 'configs')
        return 0
    if a.mode == 'stage1':
        stage1(a.width, a.steps, a.shard, a.nshards)
    elif a.mode == 'stage2':
        stage2(a.width, Ks, a.s1steps, pick_w, arms)
    else:
        final(a.width, Ks, a.s1steps, pick_w, arms)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
