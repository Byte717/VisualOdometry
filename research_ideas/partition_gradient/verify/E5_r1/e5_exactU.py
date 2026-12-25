"""E5 (SPEC section E5): using per-layer gradient "usefulness" WHILE training.

Small-data regime: digits10 with 300 train examples; planted with the first 500 train examples.
20% of the train set is a GUIDE split (seeded permutation 50_000 + seed); it is used only to measure
usefulness. Val is for selection only; test is read once per (arm, seed) in the final runs.

Network and trainer (every arm): MLP 4 x [48] (common.MLP init), SGD momentum 0.9, batch 32,
fixed number of steps (picked for the plain baseline on val with tuning seeds), one LR per arm
picked on val with tuning seeds 100-102 from {0.01, 0.03, 0.1}.

Arms
  plain_tmg     baseline B0: plain training on train-minus-guide (80% of the train set)
  plain_full    baseline B1: plain training on the full train set (equal data)
  gate          E5a: every 10 steps, layer l's LR for the next 10 steps is multiplied by
                1[cos(g_tr64_l, g_guide_l) > 0]; a gated-off layer also skips its momentum update
  scale         E5a: ... multiplied by (1 + cos)
  randgate      E5a control: layer l is gated off for a 10-step block with probability p_l,
                p_l = gate's per-layer gated fraction (mean over tuning seeds at gate's chosen LR)
  realloc       E5b: every 300 steps move 4 neurons from the lowest- to the highest-usefulness hidden layer
  realloc_rand  E5b control: random (source, destination) pair of distinct hidden layers
  realloc_inv   E5b control: from the highest- to the lowest-usefulness hidden layer
  freeze        E5c: freeze a layer once its 100-step windowed usefulness < 10% of its running peak
  freeze_fixed  E5c control: fixed bottom-up freezing schedule with the same mean saving as `freeze`
                (mean over tuning seeds at freeze's chosen LR)
  (The E5b "fixed net" control is plain_tmg.)

Definitions (layer l = weight and bias of the l-th Linear; 4 hidden layers + output layer)
  g_guide_l(theta)  gradient of the mean guide loss with respect to layer l (all guide examples)
  g_tr64_l(theta)   gradient of the mean loss on 64 random train-minus-guide examples
  usefulness of layer l over a window = - sum over its 10-step blocks [t, t+10] of
      0.5 * (g_guide_l(theta_t) + g_guide_l(theta_{t+10})) . (theta_l(t+10) - theta_l(t))
  i.e. a trapezoid estimate of how much layer l's own movement lowered the guide loss (positive = helped).
  For a hidden layer this equals the sum over its neurons of the per-neuron quantity (incoming row + bias).

Usage
  e5_training.py smoke            quick check of every arm (results name e5_training_smoke)
  e5_training.py tune <task>      tuning on val, seeds 100-102 (task: digits10 | planted)
  e5_training.py final <task>     final seeds 0-9, test read once per (arm, seed)
  e5_training.py all <task>       tune then final
  e5_training.py report           tables and verdicts from results/e5_training.jsonl
"""
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C

NAME = 'verify_E5_r1_exactU'
WIDTHS = [48, 48, 48, 48]
BS = 32
LRS = [0.01, 0.03, 0.1]
STEPS_GRID = [1500, 3000]
TUNE_SEEDS = [100, 101, 102]
FINAL_SEEDS = list(range(10))
EVERY = 10          # guide-gradient interval (steps)
TR_PROBE = 64       # size of the train batch used for g_tr64
MOVE_EVERY = 300    # E5b move interval
MOVE_K = 4          # neurons per move
MIN_WIDTH = 8       # a move that would leave the source layer narrower than this is skipped
NEW_INIT = 0.5      # new neurons: incoming weights ~ U(-b, b), b = NEW_INIT * sqrt(6 / fan_in)
FREEZE_WIN = 100    # E5c usefulness window (steps)
FREEZE_FRAC = 0.1   # freeze when window usefulness < FREEZE_FRAC * running peak
CURVE_EVERY = 500   # val accuracy recorded every this many steps (diagnostic)
ARMS = ['plain_tmg', 'plain_full', 'gate', 'scale', 'randgate',
        'realloc', 'realloc_rand', 'realloc_inv', 'freeze', 'freeze_fixed']
CONTROL = {'gate': 'randgate', 'scale': 'randgate', 'realloc': 'realloc_rand',
           'freeze': 'freeze_fixed'}
CODE_PATHS = [os.path.abspath(__file__), C.__file__]


# ----------------------------------------------------------------------------- data

def make_data(task, seed):
    if task == 'digits10':
        D = C.task_digits10(seed, n_train=300)
    elif task == 'planted':
        D = C.task_planted(seed)
        for k in ('Xtr', 'ytr', 'gtr'):
            D[k] = D[k][:500]
    else:
        raise ValueError(task)
    n = len(D['Xtr'])
    perm = np.random.default_rng(50_000 + seed).permutation(n)
    ng = int(round(0.2 * n))
    D['guide'] = torch.as_tensor(np.sort(perm[:ng]))
    D['tmg'] = np.sort(perm[ng:])
    return D


# ----------------------------------------------------------------------------- helpers

def make_opt(model, lr):
    groups = [{'params': [L.weight, L.bias], 'lr': lr} for L in model.layers]
    return torch.optim.SGD(groups, lr=lr, momentum=0.9)


def layer_sizes(model):
    return [L.weight.numel() + L.bias.numel() for L in model.layers]


def flat_layers(model):
    return [torch.cat([L.weight.detach().reshape(-1), L.bias.detach().reshape(-1)]) for L in model.layers]


def layer_grads(model, X, y, n_out):
    """Per-layer flat gradient of the mean loss on (X, y); None for a frozen layer."""
    params, owner = [], []
    for l, L in enumerate(model.layers):
        for p in (L.weight, L.bias):
            if p.requires_grad:
                params.append(p)
                owner.append(l)
    out = [[] for _ in model.layers]
    if params:
        loss = C.loss_fn(model(X), y, n_out)
        for l, g in zip(owner, torch.autograd.grad(loss, params)):
            out[l].append(g.reshape(-1))
    return [torch.cat(o) if o else None for o in out]


def get_bufs(model, opt):
    bufs = {}
    for l, L in enumerate(model.layers):
        for nm in ('weight', 'bias'):
            p = getattr(L, nm)
            b = opt.state[p].get('momentum_buffer') if p in opt.state else None
            bufs[(l, nm)] = torch.zeros_like(p.detach()) if b is None else b.detach().clone()
    return bufs


def set_layer(model, l, W, b):
    L = nn.Linear(W.shape[1], W.shape[0])
    with torch.no_grad():
        L.weight.copy_(W)
        L.bias.copy_(b)
    model.layers[l] = L


def rebuild_opt(model, bufs, lrs):
    """New optimizer for the changed network; momentum buffers carried over (sliced / zero-padded)."""
    opt = make_opt(model, lrs[0])
    for l, L in enumerate(model.layers):
        opt.param_groups[l]['lr'] = lrs[l]
        for nm in ('weight', 'bias'):
            p = getattr(L, nm)
            assert bufs[(l, nm)].shape == p.shape
            opt.state[p]['momentum_buffer'] = bufs[(l, nm)].clone()
    return opt


@torch.no_grad()
def remove_neurons(model, bufs, src, k, Xref):
    """Remove the k least important neurons of hidden layer `src`.

    importance_j = ||W_{src+1}[:, j]||_2 * mean_x h_j(x) on Xref (post-ReLU, so >= 0).
    The removed neurons' MEAN contribution W_{src+1}[:, j] * mean h_j is added to the next layer's
    bias (mean replacement), so the function changes only by the removed neurons' fluctuation.
    """
    h = model.hidden(Xref)[src]
    a = h.mean(0)
    Wn = model.layers[src + 1].weight
    imp = Wn.norm(dim=0) * a
    order = torch.argsort(imp)
    rem, keep = order[:k], torch.sort(order[k:]).values
    Ws, bs = model.layers[src].weight[keep].clone(), model.layers[src].bias[keep].clone()
    bn = model.layers[src + 1].bias + Wn[:, rem] @ a[rem]
    Wn2 = Wn[:, keep].clone()
    set_layer(model, src, Ws, bs)
    set_layer(model, src + 1, Wn2, bn)
    bufs[(src, 'weight')] = bufs[(src, 'weight')][keep]
    bufs[(src, 'bias')] = bufs[(src, 'bias')][keep]
    bufs[(src + 1, 'weight')] = bufs[(src + 1, 'weight')][:, keep]
    return [float(v) for v in imp[rem]]


@torch.no_grad()
def add_neurons(model, bufs, dst, k, gen):
    """Add k neurons to hidden layer `dst`: random incoming weights, zero bias, ZERO outgoing weights
    (so the network function is unchanged). Momentum buffers of the new entries are zero."""
    W, b = model.layers[dst].weight, model.layers[dst].bias
    fan_in = W.shape[1]
    bound = NEW_INIT * math.sqrt(6.0 / fan_in)
    Wnew = (torch.rand(k, fan_in, generator=gen) * 2 - 1) * bound
    set_layer(model, dst, torch.cat([W, Wnew]), torch.cat([b, torch.zeros(k)]))
    Wn = model.layers[dst + 1].weight
    set_layer(model, dst + 1, torch.cat([Wn, torch.zeros(Wn.shape[0], k)], 1), model.layers[dst + 1].bias)
    bufs[(dst, 'weight')] = torch.cat([bufs[(dst, 'weight')], torch.zeros(k, fan_in)])
    bufs[(dst, 'bias')] = torch.cat([bufs[(dst, 'bias')], torch.zeros(k)])
    bufs[(dst + 1, 'weight')] = torch.cat([bufs[(dst + 1, 'weight')], torch.zeros(Wn.shape[0], k)], 1)


def bottom_up_schedule(target, sizes, steps):
    """Freeze step per layer, bottom-up, evenly spaced: t_l = t0 + l * (steps - t0) / L, clipped to
    [0, steps]; t0 found by bisection so that the weight-gradient saving equals `target`."""
    L, P = len(sizes), float(sum(sizes))

    def sched(t0):
        return [int(min(max(round((t0 + l * (steps - t0) / L) / EVERY) * EVERY, 0), steps)) for l in range(L)]

    def saving(t0):
        return sum(p * (steps - t) for p, t in zip(sizes, sched(t0))) / (P * steps)

    lo, hi = -50.0 * steps, float(steps)  # saving(lo) ~ 1, saving(hi) = 0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if saving(mid) > target:
            lo = mid
        else:
            hi = mid
    s_hi, s_lo = sched(hi), sched(lo)
    best = s_hi if abs(saving(hi) - target) <= abs(saving(lo) - target) else s_lo
    return best


_GQ, _GW = np.polynomial.legendre.leggauss(8)
_GQ, _GW = 0.5 * (_GQ + 1), 0.5 * _GW


def _exact_u(model, th0, th1, Xg, yg, n_out):
    """REVIEWER: U_l = - int_0^1 g_guide,l(theta0 + s (theta1 - theta0)) . (theta1_l - theta0_l) ds (8-pt GL)."""
    import copy
    probe = copy.deepcopy(model)
    out = [0.0 if a is not None else None for a in th0]
    for s, w in zip(_GQ, _GW):
        with torch.no_grad():
            for Lr, a, b in zip(probe.layers, th0, th1):
                f = a + float(s) * (b - a)
                nw = Lr.weight.numel()
                Lr.weight.copy_(f[:nw].reshape(Lr.weight.shape))
                Lr.bias.copy_(f[nw:])
        gs = layer_grads(probe, Xg, yg, n_out)
        for l, g in enumerate(gs):
            if g is not None and out[l] is not None:
                out[l] += -float(w) * float(g @ (th1[l] - th0[l]))
    return [o if g is not None else None for o, g in zip(out, layer_grads(probe, Xg[:1], yg[:1], n_out))]


# ----------------------------------------------------------------------------- one training run

def train(task, arm, seed, lr, steps, extra=None, eval_at=(), read_test=False):
    extra = extra or {}
    C.setup(1)
    torch.manual_seed(seed)
    t_start = time.time()
    D = make_data(task, seed)
    n_out = D['n_out']
    X, y = D['Xtr'], D['ytr']
    Xg, yg = X[D['guide']], y[D['guide']]
    idx = np.arange(len(X)) if arm == 'plain_full' else D['tmg']
    Xref = X[torch.as_tensor(idx)]
    model = C.MLP(D['d_in'], WIDTHS, n_out, seed=seed)
    sizes0 = layer_sizes(model)
    opt = make_opt(model, lr)
    batches = C.Batches(len(X), BS, seed, idx=idx)
    L = len(model.layers)
    H = L - 1  # hidden layers

    use_cos = arm in ('gate', 'scale')
    use_lca = arm in ('realloc', 'realloc_inv', 'freeze')
    rng_tr = np.random.default_rng(seed + 31_337)    # train probe batches (E5a)
    rng_arm = np.random.default_rng(seed + 7_919)     # random gating / random moves
    gen_new = torch.Generator().manual_seed(seed + 104_729)  # new-neuron init (E5b)

    lrs = [lr] * L
    off = [False] * L
    n_blocks, off_count = 0, [0] * L
    cos_hist = []                      # per block: per-layer cos (E5a)
    u_win = [0.0] * L                  # usefulness accumulated in the current window
    theta_prev = g_prev = None
    move_log, use_hist = [], []
    frozen_at = [None] * L
    peak, n_win = [None] * L, 0
    sched = extra.get('sched')
    p_off = extra.get('p_off')
    guide_cost = 0.0                   # guide/probe examples x active params (weight-gradient units)
    train_cost = 0.0                   # train examples x active params
    curve = {}
    evals = {}

    def active_params():
        return sum(p.numel() for Lr in model.layers for p in (Lr.weight, Lr.bias) if p.requires_grad)

    def freeze_layer(l, t):
        frozen_at[l] = t
        for p in (model.layers[l].weight, model.layers[l].bias):
            p.requires_grad_(False)
            p.grad = None

    t = 0
    while t < steps:
        if t % EVERY == 0:
            # ---- fixed bottom-up schedule (E5c control)
            if sched is not None:
                for l in range(L):
                    if frozen_at[l] is None and t >= sched[l]:
                        freeze_layer(l, t)
            # ---- E5a: cosine gate / scale
            if use_cos:
                gg = layer_grads(model, Xg, yg, n_out)
                pb = torch.as_tensor(rng_tr.choice(idx, size=min(TR_PROBE, len(idx)), replace=False))
                gt = layer_grads(model, X[pb], y[pb], n_out)
                ap = active_params()
                guide_cost += (len(Xg) + len(pb)) * ap
                cs = [float(F.cosine_similarity(a, b, dim=0, eps=1e-12)) for a, b in zip(gt, gg)]
                cos_hist.append(cs)
                for l in range(L):
                    if arm == 'gate':
                        off[l] = cs[l] <= 0
                        lrs[l] = lr * (0.0 if off[l] else 1.0)
                    else:
                        off[l] = False
                        lrs[l] = lr * (1.0 + cs[l])
            elif arm == 'randgate':
                for l in range(L):
                    off[l] = bool(rng_arm.random() < p_off[l])
                    lrs[l] = 0.0 if off[l] else lr
            if arm in ('gate', 'scale', 'randgate'):
                n_blocks += 1
                for l in range(L):
                    off_count[l] += int(off[l])
                    opt.param_groups[l]['lr'] = lrs[l]
            # ---- usefulness (E5b, E5c)
            if use_lca:
                g_now = layer_grads(model, Xg, yg, n_out)
                guide_cost += len(Xg) * active_params()
                th_now = flat_layers(model)
                if theta_prev is not None:
                    # REVIEWER CHANGE: exact straight-line integral (Gauss-Legendre) instead of the 2-point trapezoid
                    for l, v in enumerate(_exact_u(model, theta_prev, th_now, Xg, yg, n_out)):
                        if v is not None and g_prev[l] is not None:
                            u_win[l] += v
                if arm in ('realloc', 'realloc_inv') and t > 0 and t % MOVE_EVERY == 0:
                    u = u_win[:H]
                    use_hist.append([round(v, 6) for v in u])
                    order = list(np.argsort(u))
                    lo_l, hi_l = int(order[0]), int(order[-1])
                    src, dst = (lo_l, hi_l) if arm == 'realloc' else (hi_l, lo_l)
                    move_log.append(_do_move(model, opt, src, dst, t, Xref, gen_new, lrs))
                    opt = move_log[-1].pop('_opt')
                    u_win = [0.0] * L
                    g_now = layer_grads(model, Xg, yg, n_out)
                    th_now = flat_layers(model)
                if arm == 'freeze' and t > 0 and t % FREEZE_WIN == 0:
                    n_win += 1
                    use_hist.append([round(v, 6) for v in u_win])
                    for l in range(L):
                        if frozen_at[l] is not None:
                            continue
                        peak[l] = u_win[l] if peak[l] is None else max(peak[l], u_win[l])
                        if n_win >= 2 and u_win[l] < FREEZE_FRAC * peak[l]:
                            freeze_layer(l, t)
                    u_win = [0.0] * L
                    g_now = layer_grads(model, Xg, yg, n_out)
                g_prev, theta_prev = g_now, th_now
            # ---- E5b control: random moves
            if arm == 'realloc_rand' and t > 0 and t % MOVE_EVERY == 0:
                src, dst = (int(v) for v in rng_arm.choice(H, size=2, replace=False))
                move_log.append(_do_move(model, opt, src, dst, t, Xref, gen_new, lrs))
                opt = move_log[-1].pop('_opt')
        if all(f is not None for f in frozen_at):
            break  # everything frozen: the model can no longer change
        b = next(batches)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(model(X[b]), y[b], n_out).backward()
        for l in range(L):
            if off[l]:
                model.layers[l].weight.grad = None
                model.layers[l].bias.grad = None
        train_cost += len(b) * sum(p.numel() for Lr in model.layers for p in (Lr.weight, Lr.bias)
                                   if p.grad is not None)
        opt.step()
        t += 1
        if t % CURVE_EVERY == 0:
            curve[t] = round(C.evaluate(model, D['Xva'], D['yva'], n_out)[0], 4)
        if t in eval_at:
            evals[t] = C.evaluate(model, D['Xva'], D['yva'], n_out)[0]
    for s in eval_at:  # if training stopped early (all frozen), later evals equal the final model
        if s not in evals:
            evals[s] = C.evaluate(model, D['Xva'], D['yva'], n_out)[0]

    va, va_loss = C.evaluate(model, D['Xva'], D['yva'], n_out)
    tr_acc, _ = C.evaluate(model, Xref, y[torch.as_tensor(idx)], n_out)
    gd_acc, gd_loss = C.evaluate(model, Xg, yg, n_out)
    P0 = float(sum(sizes0))
    out = dict(val_acc=va, val_loss=va_loss, train_acc=tr_acc, guide_acc=gd_acc, guide_loss=gd_loss,
               val_curve=curve, val_at={str(k): v for k, v in evals.items()},
               widths=[Lr.out_features for Lr in model.layers[:-1]], params=C.n_params(model),
               params0=int(P0), sec=round(time.time() - t_start, 2))
    if read_test:
        out['test_acc'], out['test_loss'] = C.evaluate(model, D['Xte'], D['yte'], n_out)
    if arm in ('gate', 'scale', 'randgate'):
        out['gated_frac'] = [round(c / max(n_blocks, 1), 4) for c in off_count]
        if cos_hist:
            ch = np.array(cos_hist)
            out['cos_mean'] = [round(float(v), 4) for v in ch.mean(0)]
            k = len(ch) // 6 or 1
            out['cos_mean_by_sixth'] = [[round(float(v), 3) for v in ch[i:i + k].mean(0)]
                                        for i in range(0, len(ch), k)][:6]
    if arm.startswith('realloc'):
        out['moves'] = move_log
        out['n_moves'] = sum(1 for m in move_log if not m.get('skipped'))
        out['usefulness_hist'] = use_hist
    if arm.startswith('freeze'):
        sz = sizes0  # layer shapes never change in freeze arms
        out['frozen_at'] = frozen_at
        out['saving'] = sum(p * (steps - (ft if ft is not None else steps)) for p, ft in zip(sz, frozen_at)) / (P0 * steps)
        out['usefulness_hist'] = use_hist
        out['sched'] = sched
    out['guide_cost_rel'] = guide_cost / (P0 * BS * steps)        # extra weight-gradient work, relative
    out['train_cost_rel'] = train_cost / (P0 * BS * steps)        # train weight-gradient work, relative
    return out


def _do_move(model, opt, src, dst, t, Xref, gen, lrs):
    w = [Lr.out_features for Lr in model.layers[:-1]]
    if w[src] - MOVE_K < MIN_WIDTH:
        return {'t': t, 'src': src, 'dst': dst, 'skipped': True, '_opt': opt}
    bufs = get_bufs(model, opt)
    imp = remove_neurons(model, bufs, src, MOVE_K, Xref)
    add_neurons(model, bufs, dst, MOVE_K, gen)
    new_opt = rebuild_opt(model, bufs, lrs)
    return {'t': t, 'src': src, 'dst': dst, 'removed_importance': [round(v, 5) for v in imp], '_opt': new_opt}


# ----------------------------------------------------------------------------- tuning / final

def _done(rows, code, kind, task, arm, seed, lr):
    return any(r.get('kind') == kind and r.get('code') == code and r.get('task') == task and
               r.get('arm') == arm and r.get('seed') == seed and r.get('lr') == lr for r in rows)


def _rows():
    try:
        return C.read_jsonl(NAME)
    except FileNotFoundError:
        return []


def _pick_lr(rows, code, task, arm, steps):
    """Mean val accuracy over tuning seeds per LR; ties broken by grid order (smaller LR first)."""
    tab = {}
    for lr in LRS:
        v = [r['val_acc'] for r in rows if r.get('kind') == 'tune' and r.get('code') == code and
             r['task'] == task and r['arm'] == arm and r['lr'] == lr]
        tab[lr] = float(np.mean(v)) if v else float('nan')
    best = max(LRS, key=lambda a: (tab[a], -LRS.index(a)))
    return best, tab


def tune(task):
    rec = C.Recorder(NAME, CODE_PATHS)
    code = rec.code
    rows = _rows()

    def run(arm, seed, lr, steps, extra=None, eval_at=()):
        if _done(rows, code, 'tune', task, arm, seed, lr):
            return
        r = train(task, arm, seed, lr, steps, extra, eval_at=eval_at)
        row = dict(kind='tune', task=task, arm=arm, seed=seed, lr=lr, steps=steps, extra=extra, **r)
        rec.write(**row)
        rows.append(dict(row, code=code))
        print(f'tune {task} {arm:13s} seed {seed} lr {lr:<5} val {r["val_acc"]:.4f} '
              f'({r["sec"]}s)', flush=True)

    # 1) plain_tmg picks (lr, steps); 1500 is read inside the 3000-step run (same trajectory, constant LR)
    for lr in LRS:
        for s in TUNE_SEEDS:
            run('plain_tmg', s, lr, max(STEPS_GRID), eval_at=tuple(STEPS_GRID))
    tab = {}
    for lr in LRS:
        for st in STEPS_GRID:
            v = [r['val_at'][str(st)] for r in rows if r.get('kind') == 'tune' and r.get('code') == code and
                 r['task'] == task and r['arm'] == 'plain_tmg' and r['lr'] == lr]
            tab[(lr, st)] = float(np.mean(v))
    lr0, steps = max(tab, key=lambda k: (tab[k], -k[1], -LRS.index(k[0])))
    rec.write(kind='choice', task=task, arm='plain_tmg', lr=lr0, steps=steps,
              table={f'{a}|{b}': v for (a, b), v in tab.items()})
    print(f'choice {task} plain_tmg lr {lr0} steps {steps} table {tab}', flush=True)

    # 2) every other arm picks its own LR at those steps
    choice = {}
    for arm in ['plain_full', 'gate', 'scale', 'realloc', 'realloc_rand', 'realloc_inv', 'freeze']:
        for lr in LRS:
            for s in TUNE_SEEDS:
                run(arm, s, lr, steps)
        best, t2 = _pick_lr(rows, code, task, arm, steps)
        choice[arm] = best
        rec.write(kind='choice', task=task, arm=arm, lr=best, steps=steps, table={str(k): v for k, v in t2.items()})
        print(f'choice {task} {arm} lr {best} table {t2}', flush=True)

    # 3) randgate: per-layer gated fraction of `gate` on tuning seeds at gate's LR
    gr = [r for r in rows if r.get('kind') == 'tune' and r.get('code') == code and r['task'] == task and
          r['arm'] == 'gate' and r['lr'] == choice['gate']]
    p_off = [round(float(v), 4) for v in np.mean([r['gated_frac'] for r in gr], 0)]
    for lr in LRS:
        for s in TUNE_SEEDS:
            run('randgate', s, lr, steps, extra={'p_off': p_off})
    best, t2 = _pick_lr(rows, code, task, 'randgate', steps)
    rec.write(kind='choice', task=task, arm='randgate', lr=best, steps=steps, extra={'p_off': p_off},
              table={str(k): v for k, v in t2.items()})
    print(f'choice {task} randgate lr {best} p_off {p_off} table {t2}', flush=True)

    # 4) freeze_fixed: bottom-up schedule with freeze's mean saving on tuning seeds at freeze's LR
    fr = [r for r in rows if r.get('kind') == 'tune' and r.get('code') == code and r['task'] == task and
          r['arm'] == 'freeze' and r['lr'] == choice['freeze']]
    target = float(np.mean([r['saving'] for r in fr]))
    D = make_data(task, TUNE_SEEDS[0])
    sizes = layer_sizes(C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=0))
    sched = bottom_up_schedule(target, sizes, steps)
    for lr in LRS:
        for s in TUNE_SEEDS:
            run('freeze_fixed', s, lr, steps, extra={'sched': sched})
    best, t2 = _pick_lr(rows, code, task, 'freeze_fixed', steps)
    rec.write(kind='choice', task=task, arm='freeze_fixed', lr=best, steps=steps,
              extra={'sched': sched, 'target_saving': target}, table={str(k): v for k, v in t2.items()})
    print(f'choice {task} freeze_fixed lr {best} sched {sched} target {target:.4f} table {t2}', flush=True)
    return 0


def _choices(rows, code, task):
    ch = {}
    for r in rows:
        if r.get('kind') == 'choice' and r.get('code') == code and r['task'] == task:
            ch[r['arm']] = r  # latest wins
    return ch


def final(task):
    rec = C.Recorder(NAME, CODE_PATHS)
    code = rec.code
    rows = _rows()
    ch = _choices(rows, code, task)
    missing = [a for a in ARMS if a not in ch]
    if missing:
        print('missing choices for', missing, '- run tune first', flush=True)
        return 2
    for s in FINAL_SEEDS:
        for arm in ARMS:
            c = ch[arm]
            if _done(rows, code, 'final', task, arm, s, c['lr']):
                continue
            r = train(task, arm, s, c['lr'], c['steps'], c.get('extra'), read_test=True)
            row = dict(kind='final', task=task, arm=arm, seed=s, lr=c['lr'], steps=c['steps'],
                       extra=c.get('extra'), **r)
            rec.write(**row)
            rows.append(dict(row, code=code))
            print(f'final {task} {arm:13s} seed {s} lr {c["lr"]:<5} val {r["val_acc"]:.4f} '
                  f'test {r["test_acc"]:.4f} ({r["sec"]}s)', flush=True)
    return 0


# ----------------------------------------------------------------------------- report

def verdict_gain(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def verdict_compute(saving, ci):
    """E5c compute mark: saves >= 20% of backward weight-gradient compute at <= 0.3 points loss."""
    if saving >= 0.20 and ci['lo'] > -0.3:
        return 'WORKS'
    if saving < 0.20 or ci['hi'] < -0.3:
        return 'FAILS'
    return 'UNCLEAR'


def report():
    rows = _rows()
    code = C.code_identity(*CODE_PATHS)
    fin = [r for r in rows if r.get('kind') == 'final' and r.get('code') == code]
    other = {r.get('code') for r in rows if r.get('kind') == 'final'} - {code}
    if other:
        print('NOTE: final rows with other code identities ignored:', other)
    print(f'code identity {code}; final rows {len(fin)}')
    for task in ('digits10', 'planted'):
        R = {}
        for r in fin:
            if r['task'] == task:
                R.setdefault(r['arm'], {})[r['seed']] = r
        if not R:
            continue
        ch = _choices(rows, code, task)
        print(f'\n## {task}  (steps {ch["plain_tmg"]["steps"]})\n')
        print('| arm | LR | n | val acc % | test acc % | train acc % | guide acc % | sec/run | extra work |')
        print('|---|---|---|---|---|---|---|---|---|')
        for arm in ARMS:
            if arm not in R:
                continue
            rs = [R[arm][s] for s in sorted(R[arm])]
            f = lambda k: 100 * np.mean([r[k] for r in rs])
            print(f'| {arm} | {ch[arm]["lr"]} | {len(rs)} | {f("val_acc"):.2f} | {f("test_acc"):.2f} | '
                  f'{f("train_acc"):.2f} | {f("guide_acc"):.2f} | {np.mean([r["sec"] for r in rs]):.1f} | '
                  f'{np.mean([r["guide_cost_rel"] for r in rs]):.3f} |')
        print('\nPaired test-accuracy differences (arm - reference), points; mean [95% CI] wins/losses; verdict\n')
        print('| arm | vs plain_tmg (B0) | vs plain_full (B1) | vs own control |')
        print('|---|---|---|---|')
        for arm in ARMS:
            if arm not in R or arm in ('plain_tmg',):
                continue
            cells = []
            for ref in ('plain_tmg', 'plain_full', CONTROL.get(arm)):
                if ref is None or ref == arm or ref not in R:
                    cells.append('-')
                    continue
                seeds = sorted(set(R[arm]) & set(R[ref]))
                d = [100 * (R[arm][s]['test_acc'] - R[ref][s]['test_acc']) for s in seeds]
                ci = C.paired_ci(d)
                cells.append(f'{ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] {ci["wins"]}/{ci["losses"]} '
                             f'{verdict_gain(ci)} (n={ci["n"]})')
            print(f'| {arm} | ' + ' | '.join(cells) + ' |')
        if 'realloc_inv' in R and 'realloc' in R:
            seeds = sorted(set(R['realloc']) & set(R['realloc_inv']))
            d = [100 * (R['realloc'][s]['test_acc'] - R['realloc_inv'][s]['test_acc']) for s in seeds]
            ci = C.paired_ci(d)
            print(f'\nrealloc - realloc_inv: {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] '
                  f'{ci["wins"]}/{ci["losses"]} {verdict_gain(ci)}')
        # E5a diagnostics
        for arm in ('gate', 'scale', 'randgate'):
            if arm in R:
                rs = list(R[arm].values())
                print(f'{arm}: gated fraction per layer (mean over seeds) '
                      f'{np.round(np.mean([r["gated_frac"] for r in rs], 0), 3).tolist()}'
                      + (f'; mean cos per layer {np.round(np.mean([r["cos_mean"] for r in rs], 0), 3).tolist()}'
                         if 'cos_mean' in rs[0] else ''))
        # E5b diagnostics
        for arm in ('realloc', 'realloc_rand', 'realloc_inv'):
            if arm in R:
                rs = list(R[arm].values())
                W = np.array([r['widths'] for r in rs])
                print(f'{arm}: final widths mean {np.round(W.mean(0), 1).tolist()} min {W.min(0).tolist()} '
                      f'max {W.max(0).tolist()}; params mean {np.mean([r["params"] for r in rs]):.0f} '
                      f'(start {rs[0]["params0"]}); moves mean {np.mean([r["n_moves"] for r in rs]):.1f}')
                srcs = np.bincount([m['src'] for r in rs for m in r['moves'] if not m.get('skipped')], minlength=4)
                dsts = np.bincount([m['dst'] for r in rs for m in r['moves'] if not m.get('skipped')], minlength=4)
                print(f'   source-layer counts {srcs.tolist()}, destination-layer counts {dsts.tolist()}')
        # E5c
        for arm in ('freeze', 'freeze_fixed'):
            if arm in R:
                rs = [R[arm][s] for s in sorted(R[arm])]
                sv = np.array([r['saving'] for r in rs])
                net = np.array([r['saving'] - r['guide_cost_rel'] for r in rs])
                seeds = sorted(set(R[arm]) & set(R['plain_tmg']))
                d = [100 * (R[arm][s]['test_acc'] - R['plain_tmg'][s]['test_acc']) for s in seeds]
                ci = C.paired_ci(d)
                fa = np.array([[(f if f is not None else -1) for f in r['frozen_at']] for r in rs])
                print(f'{arm}: saving mean {sv.mean():.3f} (min {sv.min():.3f}, max {sv.max():.3f}); '
                      f'net of guide-gradient work {net.mean():.3f}; vs plain_tmg {ci["mean"]:+.2f} '
                      f'[{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] -> compute mark {verdict_compute(sv.mean(), ci)}; '
                      f'net-saving mark {verdict_compute(net.mean(), ci)}')
                print(f'   frozen_at per layer (median over seeds, -1 = never): '
                      f'{np.median(fa, 0).astype(int).tolist()}; min {fa.min(0).tolist()} max {fa.max(0).tolist()}')
    return 0


# ----------------------------------------------------------------------------- smoke

def smoke():
    rec = C.Recorder(NAME + '_smoke', CODE_PATHS)
    for task in ('digits10', 'planted'):
        D = make_data(task, 0)
        sizes = layer_sizes(C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=0))
        print(task, 'train', len(D['Xtr']), 'guide', len(D['guide']), 'tmg', len(D['tmg']),
              'val', len(D['Xva']), 'test', len(D['Xte']), 'layer sizes', sizes, flush=True)
        assert len(set(D['guide'].tolist()) & set(D['tmg'].tolist())) == 0
        for arm in ARMS:
            extra = {'p_off': [0.3] * 5} if arm == 'randgate' else None
            if arm == 'freeze_fixed':
                extra = {'sched': bottom_up_schedule(0.5, sizes, 600)}
            r = train(task, arm, 0, 0.03, 600, extra, eval_at=(300, 600))
            rec.write(kind='smoke', task=task, arm=arm, seed=0, lr=0.03, steps=600, extra=extra, **r)
            keys = ('val_acc', 'train_acc', 'widths', 'params', 'sec', 'guide_cost_rel', 'train_cost_rel')
            print(arm, {k: r[k] for k in keys}, {k: r[k] for k in ('gated_frac', 'n_moves', 'saving', 'frozen_at')
                                                if k in r}, flush=True)
    # function preservation of add_neurons, and mean-replacement of remove_neurons
    D = make_data('digits10', 0)
    m = C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=0)
    opt = make_opt(m, 0.03)
    C.sgd_steps(m, D['Xtr'], D['ytr'], 10, C.Batches(300, 32, 0), 50, 0.03, opt=opt)
    with torch.no_grad():
        o0 = m(D['Xva']).clone()
    bufs = get_bufs(m, opt)
    add_neurons(m, bufs, 2, 4, torch.Generator().manual_seed(0))
    with torch.no_grad():
        o1 = m(D['Xva'])
    err = float((o1 - o0).abs().max())
    opt2 = rebuild_opt(m, bufs, [0.03] * 5)
    print('add_neurons max |output change| =', err, 'widths', [L.out_features for L in m.layers[:-1]], flush=True)
    assert err < 1e-5
    remove_neurons(m, bufs, 1, 4, D['Xtr'])
    opt2 = rebuild_opt(m, bufs, [0.03] * 5)
    with torch.no_grad():
        o2 = m(D['Xva'])
    print('remove_neurons mean |output change| =', float((o2 - o0).abs().mean()), 'mean |output| =',
          float(o0.abs().mean()), 'widths', [L.out_features for L in m.layers[:-1]], flush=True)
    sz = [3120, 2352, 2352, 2352, 490]
    for tgt in (0.1, 0.5, 0.8, 0.95):
        sc = bottom_up_schedule(tgt, sz, 3000)
        sv = sum(p * (3000 - t) for p, t in zip(sz, sc)) / (sum(sz) * 3000)
        print('bottom-up target', tgt, 'sched', sc, 'achieved', round(sv, 4), flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 2:
        print(__doc__)
        return 1
    cmd = argv[1]
    if cmd == 'smoke':
        return smoke()
    if cmd == 'report':
        return report()
    task = argv[2]
    if cmd == 'tune':
        return tune(task)
    if cmd == 'final':
        return final(task)
    if cmd == 'all':
        rc = tune(task)
        return rc if rc else final(task)
    print(__doc__)
    return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
