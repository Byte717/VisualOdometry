"""T4c (SPEC_T4.md, exploratory): which backward path extrapolates on pointer chasing.

Usage (from code/):  t4cd_extrap.py check | stage2 | final | shared | all   [--variants rep,add,lin,mlp]
Rows: results/t4cd_extrap.jsonl (append-only; finished runs are skipped on restart).
Final nets: results/t4cd_nets/t4c_<protocol>_<cfg>_s<seed>.pt (state_dict).

Everything is T3's extrapolation part (t3_extrap.py), imported, not copied:
- task tcommon.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8); input pi (36) + start (6) + one-hot K-1 (8);
- training: t3_extrap.batch_fn, gen = Generator().manual_seed(70_000 + s), K uniform on {1, 2, 3} per example,
  batch 128, each example runs T = K + c passes with c = 0;
- val K in {1, 2, 3}: P['make'](2000, Generator().manual_seed(90_000 + 100 s + K), K);
- test K in {1, ..., 8}: P['make'](5000, Generator().manual_seed(80_000 + 100 s + K), K) (T3 had K <= 6;
  the sets for K <= 6 are the same: checked in `check`);
- nets t3_extrap.make_loop: common.MLP(50, [64]*5, 6, seed=s) wrapped in tcommon.Looped, path zero-initialised
  (lin, mlp), alpha0 = 1 (add); trained stacked with t3_stack (as T3), scored with the frozen forward.
T4c arms: ex-loop at the fixed pair (i, j) = (2, 3) for rep, add, lin, mlp.
Modes:
  check   built-in check: T3's ex-loop configuration (mlp_12, c = 0) at T3's picked recipe, seeds 0-9 in one
          10-net stack as in T3; must reproduce T3's recorded test rows (results/t3_extrap.jsonl).
  stage2  per variant: OPT_GRID x STEPS_GRID x tuning seeds 100-102 (15 nets per stack, 20,000 steps with a
          checkpoint at 5,000), val only.
  final   per variant at its own pick (t4cd_lib.pick_recipe), seeds 0-9 (10-net stack), test read once.
  shared  robustness table (not pre-registered): every variant at T3's picked ex-loop recipe, seeds 0-9.
Final-type rows also hold diagnostics on test: accuracy at T = K - 1, K + 1, K + 2, K + 4; the per-pass change
|z_{t+1} - z_t| / |z_t| (mean over examples) for t = 1..K + 4 and the mean |z_t| for t = 1..K + 5; accuracy at
T = K with the (untrained) K bit zeroed for K >= 4 (exploratory); path sizes.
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
import t3_extrap as E
import t4cd_lib as LB

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = E.CODE + [os.path.join(HERE, 't4cd_lib.py'), os.path.abspath(__file__)]
REC = 't4cd_extrap'
NETS = os.path.join(T.RESULTS, 't4cd_nets')
PAIR = (2, 3)
C0 = 0
VAL_KS = E.VAL_KS
TEST_KS = tuple(range(1, 9))
OFFSETS = (-1, 1, 2, 4)
EXTRA_T = 5          # trace up to T = K + 5 so that the per-pass change is defined for t = 1..K + 4
log = E.log


class Data:
    def __init__(self):
        self.c = {}

    def __call__(self, s):
        if s not in self.c:
            P = T.pointer_task(n=E.N, K=1, seed=s, with_K=True, Kmax=E.KMAX)
            val = {K: P['make'](E.N_VAL, torch.Generator().manual_seed(90_000 + 100 * s + K), K) for K in VAL_KS}
            test = {K: P['make'](E.N_TEST, torch.Generator().manual_seed(80_000 + 100 * s + K), K)
                    for K in TEST_KS}
            self.c[s] = dict(P=P, val=val, test=test)
        return self.c[s]


def cfg_of(v, i, j):
    return E.cid(v, i, j)


def t3_recipe():
    """T3's picked ex-loop recipe and configuration, read from T3's records."""
    rows = [r for r in T.read_jsonl('t3_extrap') if r.get('stage') == 'final' and r['arm'] == 'ex-loop']
    keys = {(r['cfg'], r['c'], r['opt'], r['lr'], r['steps']) for r in rows}
    assert len(keys) == 1 and len(rows) == 10, keys
    return keys.pop(), {r['seed']: r for r in rows}


def path_sizes(m):
    out = {}
    with torch.no_grad():
        if m.variant == 'add':
            out['alpha'] = float(m.alpha)
        elif m.variant == 'lin':
            out['path_F_norm'] = float(m.Fp.weight.norm())
        elif m.variant == 'mlp':
            out['path_G1_norm'] = float(m.G1.weight.norm())
            out['path_G2_norm'] = float(m.G2.weight.norm())
            out['path_G2_bias_norm'] = float(m.G2.bias.norm())
    return out


@torch.no_grad()
def pass_trace(m, X, TT):
    """Mean over examples of |z_{t+1} - z_t| / |z_t| for t = 1..TT-1, mean |z_t| for t = 1..TT, and the number
    of (example, t) pairs excluded because |z_t| = 0."""
    _, zs = m(X, T=TT, trace=True)
    ratios, norms, excluded = [], [], 0
    for t in range(TT):
        n = zs[t].norm(dim=1)
        norms.append(float(n.mean()))
        if t + 1 < TT:
            ok = n > 0
            excluded += int((~ok).sum())
            r = (zs[t + 1] - zs[t]).norm(dim=1)[ok] / n[ok]
            ratios.append(float(r.mean()) if len(r) else None)
    fin = all(x is not None and np.isfinite(x) for x in ratios) and all(np.isfinite(x) for x in norms)
    return ratios, norms, excluded, fin


def evaluate(m, d, read_test):
    row = {}
    vals = []
    for K in VAL_KS:
        X, y = d['val'][K]
        a, l, fin = S.score(E.AtT(m, K + C0), X, y, E.N, S.majority_rate(y))
        row[f'val_K{K}'] = a
        row[f'val_count_K{K}'] = LB.count(a, len(y))
        row[f'val_finite_K{K}'] = fin
        vals.append(a)
    row['val'] = float(np.mean(vals))
    row['val_count'] = sum(row[f'val_count_K{K}'] for K in VAL_KS)
    if not read_test:
        return row
    for K in TEST_KS:
        X, y = d['test'][K]
        maj = S.majority_rate(y)
        row[f'test_majority_K{K}'] = maj
        a, l, fin = S.score(E.AtT(m, K + C0), X, y, E.N, maj)
        row[f'test_K{K}'] = a
        row[f'test_finite_K{K}'] = fin
        for off in OFFSETS:
            TT = K + C0 + off
            if TT >= 1:
                row[f'test_K{K}_T{TT}'] = S.score(E.AtT(m, TT), X, y, E.N, maj)[0]
        ratios, norms, excl, fin2 = pass_trace(m, X, K + C0 + EXTRA_T)
        row[f'pchange_K{K}'] = ratios
        row[f'znorm_K{K}'] = norms
        row[f'pchange_excluded_K{K}'] = excl
        row[f'trace_finite_K{K}'] = fin2
        if K > max(VAL_KS):
            X0 = X.clone()
            X0[:, E.N * E.N + E.N:] = 0.0     # zero the one-hot K bit (never on in training for K >= 4)
            row[f'test_K{K}_noKbit'] = S.score(E.AtT(m, K + C0), X0, y, E.N, maj)[0]
    return row


def costs(m, steps):
    out = dict(params=S.n_params(m), path_params=sum(p.numel() for p in m.path_parameters()))
    for K in TEST_KS:
        out[f'macs_K{K}'] = m.macs(K + C0)
    out['macs'] = float(np.mean([m.macs(K + C0) for K in VAL_KS]))     # mean over the training K (as T3)
    out['train_macs'] = 3 * out['macs'] * E.BATCH * steps
    return out


def run_stack(rec, metas, mods, kinds, lrs, data, steps, ckpts, read_test, save=False):
    seeds = [mt['seed'] for mt in metas]
    bf = E.batch_fn(seeds, [C0] * len(metas), data)

    def on_ckpt(step, St, bad, el):
        md = E.stack_check(St, mods, metas, data)
        for g, (mt, m) in enumerate(zip(metas, mods)):
            row = dict(mt, steps=step, from_checkpoint=(step != steps), check_maxdiff=md, batch=E.BATCH,
                       elapsed_s=round(el, 1))
            final_pt = read_test and step == steps
            row.update(evaluate(m, data(mt['seed']), final_pt))
            row.update(costs(m, step))
            row.update(path_sizes(m))
            row['diverged'] = bool(bad[g]) or not all(row[f'val_finite_K{K}'] for K in VAL_KS)
            if final_pt and save:
                os.makedirs(NETS, exist_ok=True)
                fn = f"t4c_{mt['protocol']}_{mt['cfg']}_s{mt['seed']}.pt"
                torch.save(m.state_dict(), os.path.join(NETS, fn))
                row['net_file'] = fn
            rec.write(**row)
    try:
        S.train_stack(mods, kinds, lrs, bf, steps, set(ckpts), on_ckpt, E.N, log=log, log_every=5000)
    except Exception as e:
        log('ERROR ' + repr(e))
        traceback.print_exc()
        for mt in metas:
            rec.write(**dict(mt, steps=steps, error=repr(e)))


def done(protocol):
    return {(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']) for r in LB.read(REC)
            if r.get('protocol') == protocol and 'error' not in r}


def meta(protocol, v, i, j, **kw):
    return dict(item='t4c', protocol=protocol, arm='ex-loop', cfg=cfg_of(v, i, j), variant=v, i=i, j=j, c=C0,
                p=S.p_of(v), depth=E.L, width=E.W, alpha0=1.0 if v == 'add' else None, **kw)


# ----------------------------------------------------------------------------- modes

def check(data):
    """Built-in check. (a) test sets for K <= 6 equal T3's; (b) T3's ex-loop rerun reproduces T3's test rows."""
    ed = E.Data()
    for s in (0, 9, 100):
        for K in E.TEST_KS:
            a, b = ed(s)['test'][K], data(s)['test'][K]
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), (s, K)
        for K in VAL_KS:
            a, b = ed(s)['val'][K], data(s)['val'][K]
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), (s, K)
    log('check (a): val and test sets for K <= 6 equal t3_extrap.Data (seeds 0, 9, 100): ok')
    (cfg, c, o, lr, st), t3rows = t3_recipe()
    assert c == C0
    v, ij = cfg.split('_')
    i, j = int(ij[0]), int(ij[1])
    rec = T.Recorder(REC, CODE)
    d_in = data(0)['P']['d_in']
    if all((cfg, o, lr, st, s) in done('check-t3') for s in LB.FINAL):
        log('check (b): already run')
    else:
        metas = [meta('check-t3', v, i, j, stage='final', opt=o, lr=lr, seed=s) for s in LB.FINAL]
        mods = [E.make_loop(v, i, j, 3 + C0, s, d_in) for s in LB.FINAL]
        t0 = time.time()
        run_stack(rec, metas, mods, [o] * len(mods), [lr] * len(mods), data, st, [st], read_test=True, save=True)
        log(f'check (b): {cfg} {o} {lr} {st} trained in {time.time() - t0:.0f}s')
    mine = {r['seed']: r for r in LB.read(REC) if r.get('protocol') == 'check-t3' and 'error' not in r}
    n_eq, worst = 0, 0.0
    for s in LB.FINAL:
        eq = all(mine[s][f'test_K{K}'] == t3rows[s][f'test_K{K}'] for K in E.TEST_KS) and \
            all(mine[s][f'val_K{K}'] == t3rows[s][f'val_K{K}'] for K in VAL_KS)
        n_eq += eq
        worst = max(worst, max(abs(mine[s][f'test_K{K}'] - t3rows[s][f'test_K{K}']) for K in E.TEST_KS))
    log(f'check (b): {n_eq} of {len(LB.FINAL)} seeds bit-equal to T3 in val K1-3 and test K1-6; '
        f'max |test difference| {worst:.6f}')
    if n_eq < 2:
        log('check (b) FAILED: fewer than 2 seeds reproduce T3')
        return False
    return True


def stage2(data, variants):
    rec = T.Recorder(REC, CODE)
    d_in = data(LB.TUNE[0])['P']['d_in']
    i, j = PAIR
    dn = done('s2')
    for v in variants:
        metas, mods, kinds, lrs = [], [], [], []
        for o, lr in LB.OPT_GRID:
            for s in LB.TUNE:
                if all((cfg_of(v, i, j), o, lr, st, s) in dn for st in LB.STEPS_GRID):
                    continue
                metas.append(meta('s2', v, i, j, stage='s2', opt=o, lr=lr, seed=s))
                mods.append(E.make_loop(v, i, j, 3 + C0, s, d_in))
                kinds.append(o); lrs.append(lr)
        if not mods:
            continue
        t0 = time.time()
        run_stack(rec, metas, mods, kinds, lrs, data, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
        log(f'stage2 {cfg_of(v, i, j)} ({len(mods)} nets) done in {time.time() - t0:.0f}s')


def pick(v):
    i, j = PAIR
    rows = [r for r in LB.read(REC) if r.get('protocol') == 's2' and r['cfg'] == cfg_of(v, i, j)
            and 'error' not in r]
    return LB.pick_recipe(LB.totals_from_rows(rows, E.N_VAL * len(VAL_KS)))


def final(data, variants, protocol):
    rec = T.Recorder(REC, CODE)
    d_in = data(0)['P']['d_in']
    i, j = PAIR
    (_, _, o3, lr3, st3), _ = t3_recipe()
    dn = done(protocol)
    for v in variants:
        if protocol == 'final':
            o, lr, st, tot, table = pick(v)
            extra = dict(tuning_val_count=tot, tuning_val=tot / (E.N_VAL * len(VAL_KS) * len(LB.TUNE)))
        else:
            o, lr, st = o3, lr3, st3
            extra = dict(recipe_source='T3 picked ex-loop recipe (results/t3_extrap.jsonl)')
        log(f'{protocol} {cfg_of(v, i, j)}: {o} lr {lr} steps {st} {extra}')
        seeds = [s for s in LB.FINAL if (cfg_of(v, i, j), o, lr, st, s) not in dn]
        if not seeds:
            continue
        metas = [meta(protocol, v, i, j, stage='final', opt=o, lr=lr, seed=s, **extra) for s in seeds]
        mods = [E.make_loop(v, i, j, 3 + C0, s, d_in) for s in seeds]
        t0 = time.time()
        run_stack(rec, metas, mods, [o] * len(mods), [lr] * len(mods), data, st, [st], read_test=True, save=True)
        log(f'{protocol} {cfg_of(v, i, j)} done in {time.time() - t0:.0f}s')


def main(argc: int, *argv: str) -> int:
    global REC
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'stage2', 'final', 'shared', 'all'])
    ap.add_argument('--variants', default=','.join(LB.VARIANTS))
    ap.add_argument('--rec', default=REC, help='record name (smoke tests use t4cd_smoke_*)')
    ap.add_argument('--smoke', action='store_true', help='tiny grid for a code check')
    a = ap.parse_args(list(argv[1:]))
    REC = a.rec
    if a.smoke:
        LB.STEPS_GRID[:] = [20, 40]
        LB.OPT_GRID[:] = [('sgd', 0.03), ('adam', 0.003)]
        LB.FINAL[:] = [0, 1]
    C.setup(1)
    data = Data()
    variants = a.variants.split(',')
    ok = True
    if a.mode in ('check', 'all') and not a.smoke:
        ok = check(data)
        if not ok:
            log('STOP: built-in check failed')
            return 2
    if a.mode in ('stage2', 'all'):
        stage2(data, variants)
    if a.mode in ('final', 'all'):
        final(data, variants, 'final')
    if a.mode in ('shared', 'all'):
        final(data, variants, 'shared')
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
