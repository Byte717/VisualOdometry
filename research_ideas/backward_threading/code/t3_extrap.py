"""T3 item 2 (SPEC.md section T3.2, exploratory): extrapolation to more hops.

Usage (from code/):  t3_extrap.py stage1 | stage2 | final   [--rec t3_extrap]
Task: P = tcommon.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8); input = pi (36) + start (6) +
one-hot (K - 1) (8) = 50 numbers. Training: every step gen draws Ks uniform on {1, 2, 3} (128 values),
then X, y = P['make'](128, gen, Ks); gen = torch.Generator().manual_seed(70_000 + s).
Val per K in {1, 2, 3}: P['make'](2000, Generator().manual_seed(90_000 + 100 s + K), K).
Test per K in {1..6}: P['make'](5000, Generator().manual_seed(80_000 + 100 s + K), K).
Arms (width 64, 5 hidden layers):
  ex-loop       Looped(v, i, j), T = K + c passes per example (examples grouped by K; implemented as a
                per-example pass count, identical to running each K group with its own T: t3_test.py)
  ex-loop-fixT  the same configuration trained and tested with T = 3 + c for every K
  ex-plain-same / ex-plain-param / ex-plain-flop  plain MLPs with 5 / 5 + round(path / (w^2 + w)) /
                5 + (3 + c - 1)(j - i + 1 + p) hidden layers (flop: MAC-matched to T = 3 + c)
Selection: stage 1 (v, i, j, c) at Adam 0.001 / 5000 steps by mean val over K <= 3 and the tuning seeds;
stage 2 the optimiser grid of item 1 for every arm; final seeds 0-9. The ex-loop nets are also scored at
T = 3 + c (free extra, columns test_fixT_K*).
"""
import argparse
import os
import time
import traceback

import numpy as np
import torch
import torch.nn as nn

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_pointer as TP

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = TP.CODE[:-1] + [os.path.join(HERE, 't3_pointer.py'), os.path.abspath(__file__)]
REC = 't3_extrap'
TUNE, FINAL, OPT_GRID, STEPS_GRID = TP.TUNE, TP.FINAL, TP.OPT_GRID, TP.STEPS_GRID
W, L, BATCH, N, KMAX = 64, 5, 128, 6, 8
VAL_KS, TEST_KS = (1, 2, 3), (1, 2, 3, 4, 5, 6)
N_VAL, N_TEST = 2000, 5000
S1_STEPS = 5000
ARMS = ['ex-loop', 'ex-loop-fixT', 'ex-plain-same', 'ex-plain-param', 'ex-plain-flop']
log = TP.log


class Data:
    def __init__(self):
        self.c = {}

    def __call__(self, s):
        if s not in self.c:
            P = T.pointer_task(n=N, K=1, seed=s, with_K=True, Kmax=KMAX)
            val = {K: P['make'](N_VAL, torch.Generator().manual_seed(90_000 + 100 * s + K), K) for K in VAL_KS}
            test = {K: P['make'](N_TEST, torch.Generator().manual_seed(80_000 + 100 * s + K), K)
                    for K in TEST_KS}
            self.c[s] = dict(P=P, val=val, test=test)
        return self.c[s]


class AtT(nn.Module):
    """Frozen tcommon.Looped forward at a given pass count T (for common.evaluate)."""

    def __init__(self, m, TT):
        super().__init__()
        self.m, self.TT = m, TT

    def forward(self, x):
        return self.m(x, T=self.TT)


def loop_cfgs():
    out = []
    for v in ('rep', 'add', 'lin', 'mlp'):
        lo = 2 if v in ('rep', 'add') else 1
        for i in range(lo, L + 1):
            for j in range(i + 1, L + 1):
                out.append((v, i, j))
    return out


def make_loop(v, i, j, TT, s, d_in):
    base = C.MLP(d_in, [W] * L, N, seed=s)
    return T.Looped(base, i, j, TT, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)


def plain_depth(arm, v, i, j, c, d_in):
    if arm == 'ex-plain-same':
        return L
    if arm == 'ex-plain-param':
        n = sum(p.numel() for p in make_loop(v, i, j, 2, 0, d_in).path_parameters())
        return L + int(round(n / (W * W + W)))
    if arm == 'ex-plain-flop':
        return L + (3 + c - 1) * (j - i + 1 + S.p_of(v))
    raise ValueError(arm)


def make_net(arm, v, i, j, c, s, d_in):
    if arm in ('ex-loop', 'ex-loop-fixT'):
        return make_loop(v, i, j, 3 + c, s, d_in)
    return C.MLP(d_in, [W] * plain_depth(arm, v, i, j, c, d_in), N, seed=s)


def batch_fn(seeds, tex_add, data):
    """tex_add[g]: None (plain or fixed-T net) or c (net g runs K + c passes per example)."""
    uniq = sorted(set(seeds))
    gens = {s: torch.Generator().manual_seed(70_000 + s) for s in uniq}
    pos = [uniq.index(s) for s in seeds]
    use_tex = any(t is not None for t in tex_add)

    def bf(step):
        out = []
        for s in uniq:
            Ks = torch.randint(1, 4, (BATCH,), generator=gens[s])
            X, y = data(s)['P']['make'](BATCH, gens[s], Ks)
            out.append((X, y, Ks))
        X = torch.stack([out[q][0] for q in pos])
        y = torch.stack([out[q][1] for q in pos])
        if not use_tex:
            return X, y
        Tex = torch.stack([out[q][2] + tex_add[g] for g, q in enumerate(pos)])
        return X, y, Tex
    return bf


def evaluate_net(arm, m, c, d, read_test):
    row = {}
    is_loop = arm in ('ex-loop', 'ex-loop-fixT')
    vals = []
    for K in VAL_KS:
        X, y = d['val'][K]
        TT = (K + c if arm == 'ex-loop' else 3 + c) if is_loop else None
        net = AtT(m, TT) if is_loop else m
        a, l, fin = S.score(net, X, y, N, S.majority_rate(y))
        row[f'val_K{K}'] = a
        row[f'val_finite_K{K}'] = fin
        vals.append(a)
    row['val'] = float(np.mean(vals))
    if read_test:
        for K in TEST_KS:
            X, y = d['test'][K]
            maj = S.majority_rate(y)
            row[f'test_majority_K{K}'] = maj
            TT = (K + c if arm == 'ex-loop' else 3 + c) if is_loop else None
            net = AtT(m, TT) if is_loop else m
            a, l, fin = S.score(net, X, y, N, maj)
            row[f'test_K{K}'] = a
            row[f'test_finite_K{K}'] = fin
            if arm == 'ex-loop':
                a2, _, _ = S.score(AtT(m, 3 + c), X, y, N, maj)
                row[f'test_fixT_K{K}'] = a2
    return row


def costs(arm, m, c):
    """Parameters, inference MACs per example (per K for ex-loop), training MACs per step-example."""
    out = dict(params=S.n_params(m))
    if arm == 'ex-loop':
        for K in TEST_KS:
            out[f'macs_K{K}'] = m.macs(K + c)
        out['macs'] = float(np.mean([m.macs(K + c) for K in VAL_KS]))   # mean over training K
    elif arm == 'ex-loop-fixT':
        out['macs'] = m.macs(3 + c)
    else:
        out['macs'] = T.plain_macs(m)
    return out


def stack_check(St, mods, metas, data):
    """max |stacked - frozen| on 64 val examples per K <= 3 (pass counts as in training)."""
    worst = 0.0
    with torch.no_grad():
        for K in VAL_KS:
            Xs = torch.stack([data(mt['seed'])['val'][K][0][:64] for mt in metas])
            tex = None
            if St.looped:
                tex = torch.stack([torch.full((64,), (K + mt['c']) if mt['arm'] == 'ex-loop' else 3 + mt['c'])
                                   for mt in metas])
            out = St.forward(Xs, tex)
            for g, (m, mt) in enumerate(zip(mods, metas)):
                ref = m(Xs[g], T=int(tex[g, 0])) if St.looped else m(Xs[g])
                if not (torch.isfinite(ref).all() and torch.isfinite(out[g]).all()):
                    return float('nan')
                worst = max(worst, float((out[g] - ref).abs().max()))
    return worst


def run_stack(rec, metas, mods, kinds, lrs, data, steps, ckpts, read_test):
    seeds = [mt['seed'] for mt in metas]
    tex_add = [mt['c'] if mt['arm'] == 'ex-loop' else None for mt in metas]
    bf = batch_fn(seeds, tex_add, data)

    def on_ckpt(step, St, bad, el):
        md = stack_check(St, mods, metas, data)
        for g, (mt, m) in enumerate(zip(metas, mods)):
            row = dict(mt, steps=step, from_checkpoint=(step != steps), check_maxdiff=md,
                       batch=BATCH, elapsed_s=round(el, 1))
            row.update(evaluate_net(mt['arm'], m, mt['c'], data(mt['seed']), read_test and step == steps))
            row.update(costs(mt['arm'], m, mt['c']))
            row['diverged'] = bool(bad[g]) or not all(row[f'val_finite_K{K}'] for K in VAL_KS)
            row['train_macs'] = 3 * row['macs'] * BATCH * step
            rec.write(**row)
    try:
        S.train_stack(mods, kinds, lrs, bf, steps, set(ckpts), on_ckpt, N, log=log, log_every=5000)
    except Exception as e:
        log('ERROR ' + repr(e))
        traceback.print_exc()
        for mt in metas:
            rec.write(**dict(mt, steps=steps, error=repr(e)))


def done_keys(stage):
    path = os.path.join(T.RESULTS, f'{REC}.jsonl')
    if not os.path.exists(path):
        return set()
    return {(r['arm'], r['cfg'], r['c'], r['opt'], r['lr'], r['steps'], r['seed'])
            for r in T.read_jsonl(REC) if r.get('stage') == stage and 'error' not in r}


def cid(v, i, j):
    return f'{v}_{i}{j}'


def stage1(data):
    rec = T.Recorder(REC, CODE)
    d_in = data(TUNE[0])['P']['d_in']
    done = done_keys('s1')
    cfgs = loop_cfgs()
    for n, (v, i, j) in enumerate(cfgs):
        metas, mods = [], []
        for c in (0, 1):
            for s in TUNE:
                if ('ex-loop', cid(v, i, j), c, 'adam', 0.001, S1_STEPS, s) in done:
                    continue
                metas.append(dict(item='extrap', stage='s1', arm='ex-loop', cfg=cid(v, i, j), variant=v, i=i,
                                  j=j, c=c, p=S.p_of(v), depth=L, width=W, opt='adam', lr=0.001, seed=s))
                mods.append(make_loop(v, i, j, 4, s, d_in))     # T attribute = max passes (3 + 1)
        if not mods:
            continue
        t0 = time.time()
        run_stack(rec, metas, mods, ['adam'] * len(mods), [0.001] * len(mods), data, S1_STEPS, [S1_STEPS],
                  read_test=False)
        log(f'[{n + 1}/{len(cfgs)}] {cid(v, i, j)} done in {time.time() - t0:.0f}s')


def pick_s1():
    rows = [r for r in T.read_jsonl(REC) if r.get('stage') == 's1' and 'error' not in r
            and r['steps'] == S1_STEPS]
    by = {}
    for r in rows:
        by.setdefault((r['cfg'], r['c']), {})[r['seed']] = r
    if len(by) < 2 * len(loop_cfgs()) or any(len(d) < len(TUNE) for d in by.values()):
        raise RuntimeError('extrapolation stage 1 incomplete')
    table = sorted(((np.mean([d[s]['val'] for s in TUNE]), -d[TUNE[0]]['macs'], k) for k, d in by.items()),
                   reverse=True)
    (cfg, c) = table[0][2]
    v, ij = cfg.split('_')
    return v, int(ij[0]), int(ij[1]), c, float(table[0][0])


def arm_meta(arm, v, i, j, c, d_in):
    mt = dict(item='extrap', arm=arm, width=W, c=c, matched_cfg=cid(v, i, j))
    if arm in ('ex-loop', 'ex-loop-fixT'):
        mt.update(cfg=cid(v, i, j), variant=v, i=i, j=j, p=S.p_of(v), depth=L)
    else:
        dpt = plain_depth(arm, v, i, j, c, d_in)
        mt.update(cfg=f'plain_d{dpt}', variant='plain', depth=dpt)
    return mt


def stage2(data, arms):
    rec = T.Recorder(REC, CODE)
    d_in = data(TUNE[0])['P']['d_in']
    v, i, j, c, best = pick_s1()
    log(f'extrap stage-1 pick {cid(v, i, j)} c={c} mean val {best:.4f}')
    done = done_keys('s2')
    for arm in arms:
        mt0 = arm_meta(arm, v, i, j, c, d_in)
        metas, mods, kinds, lrs = [], [], [], []
        for o, lr in OPT_GRID:
            for s in TUNE:
                if all((arm, mt0['cfg'], c, o, lr, st, s) in done for st in STEPS_GRID):
                    continue
                metas.append(dict(mt0, stage='s2', opt=o, lr=lr, seed=s))
                mods.append(make_net(arm, v, i, j, c, s, d_in))
                kinds.append(o); lrs.append(lr)
        if not mods:
            continue
        t0 = time.time()
        run_stack(rec, metas, mods, kinds, lrs, data, max(STEPS_GRID), STEPS_GRID, read_test=False)
        log(f'  extrap stage2 {arm} ({len(mods)} nets) done in {time.time() - t0:.0f}s')


def pick_s2(arm, cfg, c):
    rows = [r for r in T.read_jsonl(REC) if r.get('stage') == 's2' and r['arm'] == arm and r['cfg'] == cfg
            and r['c'] == c and 'error' not in r]
    by = {}
    for r in rows:
        by.setdefault((r['opt'], r['lr'], r['steps']), {})[r['seed']] = r['val']
    cand = []
    for gi, (o, lr) in enumerate(OPT_GRID):
        for st in STEPS_GRID:
            d = by.get((o, lr, st), {})
            if len(d) < len(TUNE):
                raise RuntimeError(f'extrap stage 2 incomplete {arm} {o} {lr} {st}')
            cand.append((np.mean([d[s] for s in TUNE]), -st, -gi, o, lr, st))
    cand.sort(reverse=True)
    return cand[0][3], cand[0][4], cand[0][5], float(cand[0][0])


def final(data, arms):
    rec = T.Recorder(REC, CODE)
    d_in = data(TUNE[0])['P']['d_in']
    v, i, j, c, _ = pick_s1()
    done = done_keys('final')
    for arm in arms:
        mt0 = arm_meta(arm, v, i, j, c, d_in)
        o, lr, st, mv = pick_s2(arm, mt0['cfg'], c)
        log(f'extrap final {arm} {mt0["cfg"]} c={c}: {o} lr {lr} steps {st} (tuning val {mv:.4f})')
        seeds = [s for s in FINAL if (arm, mt0['cfg'], c, o, lr, st, s) not in done]
        if not seeds:
            continue
        metas = [dict(mt0, stage='final', opt=o, lr=lr, seed=s, tuning_val=mv) for s in seeds]
        mods = [make_net(arm, v, i, j, c, s, d_in) for s in seeds]
        t0 = time.time()
        run_stack(rec, metas, mods, [o] * len(seeds), [lr] * len(seeds), data, st, [st], read_test=True)
        log(f'  extrap final {arm} done in {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    global REC, S1_STEPS, OPT_GRID, STEPS_GRID, TUNE, FINAL
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['stage1', 'stage2', 'final', 'all'])
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--rec', default='t3_extrap')
    ap.add_argument('--smoke', action='store_true', help='tiny grid for a code check (use --rec t3_smoke_*)')
    a = ap.parse_args(list(argv[1:]))
    REC = a.rec
    if a.smoke:
        S1_STEPS, STEPS_GRID, OPT_GRID, FINAL = 30, [20, 40], [('sgd', 0.03), ('adam', 0.003)], [0, 1]
        globals()['loop_cfgs'] = lambda: [('rep', 2, 4), ('mlp', 1, 3)]
    C.setup(1)
    data = Data()
    arms = a.arms.split(',')
    if a.mode in ('stage1', 'all'):
        stage1(data)
    if a.mode in ('stage2', 'all'):
        stage2(data, arms)
    if a.mode in ('final', 'all'):
        final(data, arms)
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
