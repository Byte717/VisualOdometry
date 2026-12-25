"""T1 helpers (SPEC.md section T1: a loop added to a trained net). Library module for the t1_* scripts.

Symbols (as in SPEC.md / THEORY.md): hidden layers 1..5, thread (i, j) feeds the output of hidden layer j
back into the input of hidden layer i; T = number of passes; variants rep, add, lin, mlp (tcommon.Looped).

Arms (all start from the same trained base net of seed s and use the minibatch stream
C.Batches(n, 64, 1000 + s), so arms differ only in the model):
  ft-loop         Looped(base, i, j, T, v, path_init='zero') (add: alpha0 = 0), all parameters trained
  ft-noloop       the base itself, all parameters trained
  ft-adapter      Adapted(base, j, kind) (kind = picked loop's variant; lin for a picked rep/add), all trained
  ft-deeper       deepen(base, j, (T-1)(j-i+1+p)), p = 0 / 0 / 1 / 2 for rep / add / lin / mlp, all trained
  ft-loop-random  picked lin/mlp loop with path_init='random', path frozen, base trained;
                  for a picked rep/add loop: rep with the same (i, j, T)
  lo-loop         Looped(..., path_init='zero'), base frozen, only path_parameters() trained
  lo-adapter      Adapted(base, j, kind), base frozen, only the adapter trained
"""
import copy
import math
import os
import time

import numpy as np
import torch

import tcommon as T
from tcommon import C

HERE = os.path.dirname(os.path.abspath(__file__))
NETS = os.path.join(T.RESULTS, 't1_nets')

TASKS = ['planted', 'global', 'digits2', 'digits10']
ARCHS = ['mlp64', 'mlp32', 'res64']
TUNE = [100, 101, 102]
FINAL = list(range(10))
FRESH = list(range(10, 20))
BASE_GRID = [(lr, st) for lr in (0.01, 0.03, 0.1) for st in (2000, 4000)]
S2_GRID = [(lr, st) for lr in (0.003, 0.01, 0.03) for st in (1000, 2000)]
S1_RECIPE = (0.01, 2000)
BS = 64
P_PATH = {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}
FT_ARMS = ['ft-loop', 'ft-noloop', 'ft-adapter', 'ft-deeper', 'ft-loop-random']
LO_ARMS = ['lo-loop', 'lo-adapter']
ADAPTER_JS = [2, 3, 4, 5]          # the j values a loop can use (i < j)
ROUND = 7                         # decimals used to detect ties in mean val accuracy


def code_paths(*scripts):
    return ([os.path.join(HERE, 'tcommon.py'), os.path.join(HERE, 't1_lib.py'),
             os.path.join(T.PG_CODE, 'common.py')] + [os.path.join(HERE, s) for s in scripts])


def chance(n_out):
    return 0.5 if n_out == 1 else 1.0 / n_out


# ----------------------------------------------------------------------------- configurations

def pairs(variant):
    lo = 2 if variant in ('rep', 'add') else 1
    return [(i, j) for i in range(lo, 6) for j in range(i + 1, 6)]


def ft_configs():
    """The 64 fine-tune configurations: rep, add, lin, mlp x their pairs x T in {2, 3}."""
    return [dict(variant=v, i=i, j=j, T=t) for v in ('rep', 'add', 'lin', 'mlp') for (i, j) in pairs(v)
            for t in (2, 3)]


def lo_configs():
    """Loop-only configurations: add, lin, mlp x their pairs x T in {2, 3} (52)."""
    return [dict(variant=v, i=i, j=j, T=t) for v in ('add', 'lin', 'mlp') for (i, j) in pairs(v)
            for t in (2, 3)]


def lo_adapter_configs():
    return [dict(j=j, kind=k) for j in ADAPTER_JS for k in ('lin', 'mlp')]


def cfg_key(cfg):
    keys = ('variant', 'i', 'j', 'T', 'kind', 'n_new')
    return '|'.join(f'{k}={cfg.get(k)}' for k in keys)


def controls_from_pick(cfg):
    """Configurations of the ft controls for a picked ft-loop configuration (SPEC T1.3)."""
    v, i, j, t = cfg['variant'], cfg['i'], cfg['j'], cfg['T']
    out = {'ft-loop': dict(cfg), 'ft-noloop': {}}
    out['ft-adapter'] = dict(j=j, kind=v if v in ('lin', 'mlp') else 'lin')
    out['ft-deeper'] = dict(j=j, n_new=(t - 1) * (j - i + 1 + P_PATH[v]), loop_i=i, loop_T=t, loop_variant=v)
    out['ft-loop-random'] = dict(variant=v if v in ('lin', 'mlp') else 'rep', i=i, j=j, T=t)
    return out


# ----------------------------------------------------------------------------- data, nets

_DATA = {}


def data(task, seed):
    if (task, seed) not in _DATA:
        _DATA[(task, seed)] = C.TASKS[task](seed)
    return _DATA[(task, seed)]


def make_base(arch, D, seed):
    if arch == 'mlp64':
        return C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    if arch == 'mlp32':
        return C.MLP(D['d_in'], [32] * 5, D['n_out'], seed=seed)
    if arch == 'res64':
        return T.ResMLP(D['d_in'], 64, 5, D['n_out'], seed=seed)
    raise ValueError(arch)


def base_file(arch, task, seed, lr, steps):
    return os.path.join(NETS, f'{arch}_{task}_s{seed}_lr{lr}_st{steps}.pt')


def load_base(arch, task, seed, lr, steps):
    D = data(task, seed)
    m = make_base(arch, D, seed)
    m.load_state_dict(torch.load(base_file(arch, task, seed, lr, steps), weights_only=True))
    return m


def e6a_recipes():
    """E6a's picks for mlp64 (digits10, planted, global), read through e6c_kfac.picked_recipes()."""
    import e6c_kfac
    return {t: (lr, st) for t, (lr, st, _) in e6c_kfac.picked_recipes().items()}


def base_recipes():
    """(arch, task) -> (lr, steps), from the pick rows of results/t1_base.jsonl."""
    out = {}
    for r in T.read_jsonl('t1_base'):
        if r.get('kind') == 'pick':
            out[(r['arch'], r['task'])] = (r['lr'], r['steps'])
    return out


def pick_best(groups, cost, tie_key):
    """groups: key -> list of val accuracies (one per tuning seed). Highest mean wins; ties (to ROUND
    decimals) go to the lower cost, then to the lower tie_key. Returns (key, mean)."""
    scored = [(-round(float(np.mean(v)), ROUND), cost(k), tie_key(k), k) for k, v in groups.items()]
    scored.sort(key=lambda x: x[:3])
    best = scored[0]
    return best[3], -best[0]


# ----------------------------------------------------------------------------- training, evaluation

def train(model, D, stream_seed, steps, lr, params=None, batches=None, opt=None):
    """SGD momentum 0.9, batch 64 (same order of operations as common.sgd_steps), with a divergence
    check: a non-finite loss sets `diverged`; the step is still taken (faithful to the run) and training
    stops only once a parameter is non-finite (later steps could not change anything)."""
    X, y, n_out = D['Xtr'], D['ytr'], D['n_out']
    if batches is None:
        batches = C.Batches(len(X), BS, stream_seed)
    if params is None:
        params = [p for p in model.parameters() if p.requires_grad]
    if opt is None:
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9)
    model.train()
    div_step, done, last = None, 0, float('nan')
    for s in range(steps):
        b = next(batches)
        opt.zero_grad(set_to_none=True)
        loss = C.loss_fn(model(X[b]), y[b], n_out)
        loss.backward()
        opt.step()
        done = s + 1
        last = loss.item()
        if not math.isfinite(last):
            if div_step is None:
                div_step = s
            if not all(bool(torch.isfinite(p).all()) for p in params):
                break
    return dict(opt=opt, batches=batches, diverged=div_step is not None, diverged_step=div_step,
                steps_done=done, final_loss=last)


@torch.no_grad()
def evaluate(model, X, y, n_out):
    """Accuracy as in common.evaluate; chance if any prediction is non-finite (SPEC section 0)."""
    out = model(X)
    if not bool(torch.isfinite(out).all()):
        return chance(n_out), False
    pred = (out > 0).long() if n_out == 1 else out.argmax(-1)
    return float((pred == y).float().mean()), True


@torch.no_grad()
def fixed_point_ratio(looped, X):
    """Mean over inputs of |z_2 - z_1| / |z_1| (Euclidean norms of the layer-j output after pass 1 and
    pass 2). Inputs with |z_1| = 0 are excluded and counted."""
    _, zs = looped(X, T=2, trace=True)
    z1, z2 = zs[0], zs[1]
    n1 = z1.norm(dim=1)
    nd = (z2 - z1).norm(dim=1)
    ok = n1 > 0
    r = nd[ok] / n1[ok]
    finite = bool(torch.isfinite(r).all())
    return (float(r.mean()) if len(r) and finite else float('inf')), int((~ok).sum()), finite


# ----------------------------------------------------------------------------- arms

def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def build(arm, base, cfg, seed):
    """Returns (model, trainable parameter list, inference MACs per example, path parameter count)."""
    if arm in ('ft-loop', 'lo-loop'):
        m = T.Looped(base, cfg['i'], cfg['j'], cfg['T'], cfg['variant'], path_init='zero', seed=seed)
        macs, path = m.macs(), sum(p.numel() for p in m.path_parameters())
    elif arm == 'ft-loop-random':
        m = T.Looped(base, cfg['i'], cfg['j'], cfg['T'], cfg['variant'], path_init='random', seed=seed)
        for p in m.path_parameters():
            p.requires_grad_(False)
        macs, path = m.macs(), sum(p.numel() for p in m.path_parameters())
    elif arm == 'ft-noloop':
        m = base
        macs, path = T.plain_macs(base), 0
    elif arm in ('ft-adapter', 'lo-adapter'):
        m = T.Adapted(base, cfg['j'], cfg['kind'], path_init='zero', seed=seed)
        macs, path = m.macs(), sum(p.numel() for p in m.path_parameters())
    elif arm == 'ft-deeper':
        m = T.deepen(base, cfg['j'], cfg['n_new'])
        macs, path = T.plain_macs(m), n_params(m) - n_params(base)
    else:
        raise ValueError(arm)
    if arm.startswith('lo-'):
        for p in base.parameters():
            p.requires_grad_(False)
        trainable = list(m.path_parameters())
    else:
        trainable = [p for p in m.parameters() if p.requires_grad]
    return m, trainable, int(macs), int(path)


def run_arm(rec, stage, arch, task, seed, arm, cfg, lr, steps, recipe, read_test, extra=None):
    """Build arm `arm` on the base of (arch, task, seed), fine-tune, evaluate, write one row."""
    t0 = time.time()
    row = dict(stage=stage, arch=arch, task=task, seed=seed, arm=arm, regime=arm.split('-')[0],
               cfg=cfg_key(cfg), **{k: cfg.get(k) for k in ('variant', 'i', 'j', 'T', 'kind', 'n_new')},
               lr=lr, steps=steps, stream_seed=1000 + seed, base_lr=recipe[0], base_steps=recipe[1])
    if extra:
        row.update(extra)
    try:
        D = data(task, seed)
        base = load_base(arch, task, seed, *recipe)
        row['base_val'] = evaluate(base, D['Xva'], D['yva'], D['n_out'])[0]
        m, trainable, macs, path = build(arm, base, cfg, seed)
        row['val0'] = evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
        row.update(params=n_params(m), trainable=int(sum(p.numel() for p in trainable)), path_params=path,
                   macs=macs, train_macs=3 * macs * BS * steps)
        res = train(m, D, 1000 + seed, steps, lr, params=trainable)
        row.update(diverged=res['diverged'], diverged_step=res['diverged_step'], steps_done=res['steps_done'],
                   final_loss=res['final_loss'] if math.isfinite(res['final_loss']) else str(res['final_loss']))
        row['val'], row['finite_val'] = evaluate(m, D['Xva'], D['yva'], D['n_out'])
        if read_test:
            row['test'], row['finite_test'] = evaluate(m, D['Xte'], D['yte'], D['n_out'])
        else:
            row['test'] = None
    except Exception as e:  # recorded, never silently dropped
        row['error'] = f'{type(e).__name__}: {e}'
    row['train_s'] = round(time.time() - t0, 2)
    rec.write(**row)
    return row


def done_keys(rows):
    return {(r['stage'], r['arch'], r['task'], r['seed'], r['arm'], r['cfg'], r['lr'], r['steps']) for r in rows}


def row_key(stage, arch, task, seed, arm, cfg, lr, steps):
    return (stage, arch, task, seed, arm, cfg_key(cfg), lr, steps)


def read_rows(name):
    p = os.path.join(T.RESULTS, f'{name}.jsonl')
    return T.read_jsonl(name) if os.path.exists(p) else []


# ----------------------------------------------------------------------------- selection

def pick_config(rows, arch, task, arm, configs):
    """Stage 1: configuration with the best mean val over the tuning seeds at S1_RECIPE.
    Ties go to fewer MACs (mean over the tuning seeds' rows), then to the configuration key."""
    groups, macs = {}, {}
    want = {cfg_key(c): c for c in configs}
    for r in rows:
        if (r['stage'] == 's1' and r['arch'] == arch and r['task'] == task and r['arm'] == arm
                and (r['lr'], r['steps']) == S1_RECIPE and r['seed'] in TUNE and r['cfg'] in want):
            if 'error' in r:
                raise RuntimeError(f'stage-1 row with error: {r["error"]}')
            groups.setdefault(r['cfg'], {})[r['seed']] = r['val']
            macs[r['cfg']] = r['macs']
    missing = [k for k in want if len(groups.get(k, {})) != len(TUNE)]
    if missing:
        raise RuntimeError(f'stage 1 incomplete for {arch} {task} {arm}: {len(missing)} configurations missing')
    key, mean = pick_best({k: list(v.values()) for k, v in groups.items()}, lambda k: macs[k], lambda k: k)
    return want[key], mean


def pick_recipe(rows, arch, task, arm):
    """Stage 2: (lr, steps) with the best mean val over the tuning seeds; ties go to fewer steps
    (fewer training MACs), then to the smaller lr."""
    groups, cfg = {}, None
    for r in rows:
        if r['stage'] == 's2' and r['arch'] == arch and r['task'] == task and r['arm'] == arm and r['seed'] in TUNE:
            if 'error' in r:
                raise RuntimeError(f'stage-2 row with error: {r["error"]}')
            groups.setdefault((r['lr'], r['steps']), {})[r['seed']] = r['val']
            cfg = r['cfg']
    missing = [g for g in S2_GRID if len(groups.get(g, {})) != len(TUNE)]
    if missing:
        raise RuntimeError(f'stage 2 incomplete for {arch} {task} {arm}: {missing}')
    key, mean = pick_best({k: list(v.values()) for k, v in groups.items()}, lambda k: k[1], lambda k: k[0])
    return key, mean, cfg
