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
  freeze_fixed  E5c control (pre-registered): fixed BOTTOM-UP schedule t_l = c * (l + 1), c solved so that
                the saving equals freeze's mean saving (tuning seeds, freeze's chosen LR)
  freeze_td     E5c control (exploratory, added after review): fixed TOP-DOWN schedule t_l = c * (L - l),
                same saving target. Tests whether freeze's top-down ORDER alone explains its result.
  realloc_path, realloc_inv_path, freeze_path
                exploratory sensitivity arms (added after review): identical to realloc / realloc_inv / freeze
                except that U is integrated along the ACTUAL SGD path (every step is a straight segment; a
                PATH_NODES-node Gauss-Legendre rule per step, refined until the per-step completeness check
                passes), instead of along the straight chord of each 10-step block. Both versions satisfy
                sum_l U_l = measured guide-loss change; they differ in how that change is split among layers.
  (The E5b "fixed net" control is plain_tmg.)

Definitions (layer l = weight and bias of the l-th Linear; 4 hidden layers + output layer)
  g_guide_l(theta)  gradient of the mean guide loss with respect to layer l (all guide examples)
  g_tr64_l(theta)   gradient of the mean loss on 64 random train-minus-guide examples
  L_guide(theta)    mean guide loss
  usefulness of layer l over a window = sum over its 10-step blocks [t, t+10] of
      U_l(block) = - integral_0^1 g_guide_l(theta_t + s * dtheta) . dtheta_l ds,  dtheta = theta_{t+10} - theta_t
  (straight-line integral between the block's end points, Gauss-Legendre quadrature with U_NODES nodes,
  refined by halving the sub-intervals until the COMPLETENESS check passes:
      | sum_l U_l(block) - (L_guide(theta_t) - L_guide(theta_{t+10})) | <= U_TOL_ABS + U_TOL_REL * |true change|.)
  Positive = layer l's own movement lowered the guide loss. sum_l U_l = the measured guide-loss decrease.
  For a hidden layer this equals the sum over its neurons of the per-neuron quantity (incoming row + bias).
  v2 change (review E5_r1, B1): v1 used a 2-point trapezoid, 0.5 (g(theta_t) + g(theta_{t+10})) . dtheta_l,
  which was badly wrong on planted in early training (sum over layers up to 50x the true change). v1 is
  preserved verbatim in code/superseded_v1/e5_training.py (code identity a21eaa02d927729d).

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

NAME = 'e5_training'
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
U_NODES = 8         # Gauss-Legendre nodes per sub-interval of the usefulness line integral
U_MAX_SPLIT = 8     # at most 8 sub-intervals (64 nodes) per 10-step block
U_TOL_ABS = 1e-4    # completeness tolerance per block (absolute, in guide-loss units) ...
U_TOL_REL = 0.01    # ... plus 1% of the true guide-loss change of the block
PATH_NODES = 4      # Gauss-Legendre nodes per SGD step for the *_path arms
ARMS = ['plain_tmg', 'plain_full', 'gate', 'scale', 'randgate',
        'realloc', 'realloc_rand', 'realloc_inv', 'freeze', 'freeze_fixed', 'freeze_td',
        'realloc_path', 'realloc_inv_path', 'freeze_path']
CONTROL = {'gate': 'randgate', 'scale': 'randgate', 'realloc': 'realloc_rand',
           'freeze': 'freeze_fixed', 'realloc_path': 'realloc_rand'}
EXPLORATORY_ARMS = ('freeze_td', 'realloc_path', 'realloc_inv_path', 'freeze_path')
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


def lin_sched(target, sizes, steps, order):
    """Fixed freezing schedule t_l = c * rank_l, rank_l = 1..L in the given freezing `order`, rounded to EVERY
    and clipped to [0, steps]; c found by bisection so that the weight-gradient saving equals `target`.

    v2 (review E5_r1, B2): v1 used t_l = t0 + l (steps - t0) / L, which ties the LAST layer to `steps` and,
    at a ~90% saving, had to freeze layers 0-2 at initialization (a degenerate control). Here no layer
    freezes before step c >= EVERY unless the target forces it, and the schedule is anchored at 0.
    Returns (schedule, achieved saving)."""
    L, P = len(sizes), float(sum(sizes))
    rank = {l: i + 1 for i, l in enumerate(order)}

    def sched(c):
        return [int(min(max(round(c * rank[l] / EVERY) * EVERY, 0), steps)) for l in range(L)]

    def saving(sc):
        return sum(p * (steps - t) for p, t in zip(sizes, sc)) / (P * steps)

    lo, hi = 0.0, float(steps)  # saving(sched(0)) = 1, saving(sched(steps)) = 0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if saving(sched(mid)) > target:
            lo = mid
        else:
            hi = mid
    best = min((sched(lo), sched(hi)), key=lambda sc: abs(saving(sc) - target))
    return best, saving(best)


def _gl01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w      # nodes and weights on [0, 1]


_GX, _GW = _gl01(U_NODES)


def grads_at(flats, shapes, trainable, X, y, n_out):
    """Per-layer flat gradient of the mean loss at the parameters `flats` (functional MLP forward, identical
    to common.MLP.forward); None for a non-trainable layer. Does not touch the model."""
    leaves = [f.detach().clone().requires_grad_(bool(tr)) for f, tr in zip(flats, trainable)]
    h = X
    for l, (f, (o, i)) in enumerate(zip(leaves, shapes)):
        h = F.linear(h, f[:o * i].view(o, i), f[o * i:])
        if l < len(leaves) - 1:
            h = F.relu(h)
    out = h.squeeze(-1) if h.shape[-1] == 1 else h
    loss = C.loss_fn(out, y, n_out)
    req = [f for f in leaves if f.requires_grad]
    gs = iter(torch.autograd.grad(loss, req)) if req else iter(())
    return [next(gs) if tr else None for tr in trainable]


def line_usefulness(th0, th1, shapes, trainable, Xg, yg, n_out, true_dl, nodes=U_NODES, tol_abs=U_TOL_ABS):
    """U_l = - int_0^1 g_guide_l(th0 + s (th1 - th0)) . (th1_l - th0_l) ds for every trainable layer l
    (composite Gauss-Legendre; sub-intervals doubled until sum_l U_l matches true_dl = L(th0) - L(th1)).
    Returns (U list with None for non-trainable layers, residual sum_l U_l - true_dl, nodes used)."""
    d = [b - a for a, b in zip(th0, th1)]
    gx, gw = (_GX, _GW) if nodes == U_NODES else _gl01(nodes)
    m = 1
    while True:
        u = [0.0 if tr else None for tr in trainable]
        for k in range(m):
            for x, w in zip(gx, gw):
                s = (k + float(x)) / m
                gs = grads_at([a + s * dd for a, dd in zip(th0, d)], shapes, trainable, Xg, yg, n_out)
                for l, g in enumerate(gs):
                    if g is not None:
                        u[l] += -(float(w) / m) * float(g @ d[l])
        resid = sum(v for v in u if v is not None) - true_dl
        if abs(resid) <= tol_abs + U_TOL_REL * abs(true_dl) or m >= U_MAX_SPLIT:
            return u, resid, m * nodes
        m *= 2


def step_cost(model):
    """Per-example work of one forward+backward pass, in parameter units (multiply-adds / example):
    forward P_all; weight gradients P_l of every layer with requires_grad; activation (input) gradients P_l
    of every layer l >= 1 that has a trainable layer below it (autograd must pass through it)."""
    sz = [L.weight.numel() + L.bias.numel() for L in model.layers]
    tr = [L.weight.requires_grad for L in model.layers]
    fwd = sum(sz)
    bw_w = sum(p for p, t in zip(sz, tr) if t)
    bw_a = sum(sz[l] for l in range(1, len(sz)) if any(tr[:l]))
    return fwd, bw_w, bw_a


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
    path_mode = arm.endswith('_path')
    core = arm[:-len('_path')] if path_mode else arm
    use_lca = core in ('realloc', 'realloc_inv', 'freeze')
    rng_tr = np.random.default_rng(seed + 31_337)    # train probe batches (E5a)
    rng_arm = np.random.default_rng(seed + 7_919)     # random gating / random moves
    gen_new = torch.Generator().manual_seed(seed + 104_729)  # new-neuron init (E5b)

    lrs = [lr] * L
    off = [False] * L
    n_blocks, off_count = 0, [0] * L
    cos_hist = []                      # per block: per-layer cos (E5a)
    u_win = [0.0] * L                  # usefulness accumulated in the current window
    dl_win = 0.0                       # measured guide-loss decrease in the current window
    theta_prev = l_prev = None
    l_step = None                      # path mode: guide loss at the current parameters
    u_resid, u_nodes = [], 0           # per-block completeness residuals, quadrature nodes used
    move_log, use_hist, use_all, dl_hist = [], [], [], []
    frozen_at = [None] * L
    peak, n_win = [None] * L, 0
    sched = extra.get('sched')
    p_off = extra.get('p_off')
    guide_cost = 0.0                   # guide/probe examples x active params (weight-gradient units)
    train_cost = 0.0                   # train examples x active params
    full_train = 0.0                   # train examples x (forward + all backward work), see step_cost
    full_bwd = 0.0                     # train examples x (weight + activation gradients)
    full_guide = 0.0                   # usefulness / probe work in the same full units
    steps_run = 0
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
                full_guide += (len(Xg) + len(pb)) * sum(step_cost(model))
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
                th_now = flat_layers(model)
                if path_mode:
                    if l_step is None:
                        with torch.no_grad():
                            l_step = float(C.loss_fn(model(Xg), yg, n_out))
                        full_guide += len(Xg) * step_cost(model)[0]
                    l_now = l_step
                else:
                    with torch.no_grad():
                        l_now = float(C.loss_fn(model(Xg), yg, n_out))
                    full_guide += len(Xg) * step_cost(model)[0]  # forward pass for the measured guide loss
                if theta_prev is not None and not path_mode:
                    shapes = [(Lr.out_features, Lr.in_features) for Lr in model.layers]
                    trainable = [Lr.weight.requires_grad for Lr in model.layers]
                    u, res, nn_used = line_usefulness(theta_prev, th_now, shapes, trainable, Xg, yg, n_out,
                                                      l_prev - l_now)
                    u_resid.append(res)
                    u_nodes += nn_used
                    guide_cost += nn_used * len(Xg) * active_params()
                    full_guide += nn_used * len(Xg) * sum(step_cost(model))
                    dl_win += l_prev - l_now
                    for l in range(L):
                        if u[l] is not None:
                            u_win[l] += u[l]
                if core in ('realloc', 'realloc_inv') and t > 0 and t % MOVE_EVERY == 0:
                    u = u_win[:H]
                    use_hist.append([round(v, 6) for v in u])
                    use_all.append([round(v, 6) for v in u_win])
                    dl_hist.append(round(dl_win, 6))
                    order = list(np.argsort(u))
                    lo_l, hi_l = int(order[0]), int(order[-1])
                    src, dst = (lo_l, hi_l) if core == 'realloc' else (hi_l, lo_l)
                    move_log.append(_do_move(model, opt, src, dst, t, Xref, gen_new, lrs))
                    opt = move_log[-1].pop('_opt')
                    u_win, dl_win = [0.0] * L, 0.0
                    th_now = flat_layers(model)  # the move changed the shapes (and, slightly, the function)
                    with torch.no_grad():
                        l_now = float(C.loss_fn(model(Xg), yg, n_out))
                    full_guide += len(Xg) * step_cost(model)[0]
                    l_step = l_now
                if core == 'freeze' and t > 0 and t % FREEZE_WIN == 0:
                    n_win += 1
                    use_hist.append([round(v, 6) for v in u_win])
                    dl_hist.append(round(dl_win, 6))
                    for l in range(L):
                        if frozen_at[l] is not None:
                            continue
                        peak[l] = u_win[l] if peak[l] is None else max(peak[l], u_win[l])
                        if n_win >= 2 and u_win[l] < FREEZE_FRAC * peak[l]:
                            freeze_layer(l, t)
                    u_win, dl_win = [0.0] * L, 0.0
                theta_prev, l_prev = th_now, l_now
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
        fw, bw_w, bw_a = step_cost(model)
        full_train += len(b) * (fw + bw_w + bw_a)
        full_bwd += len(b) * (bw_w + bw_a)
        steps_run += 1
        if path_mode:
            th_b = flat_layers(model)
        opt.step()
        if path_mode:  # integrate this step's straight segment (the actual SGD path)
            th_a = flat_layers(model)
            with torch.no_grad():
                l_a = float(C.loss_fn(model(Xg), yg, n_out))
            shapes = [(Lr.out_features, Lr.in_features) for Lr in model.layers]
            trainable = [Lr.weight.requires_grad for Lr in model.layers]
            u, res, nn_used = line_usefulness(th_b, th_a, shapes, trainable, Xg, yg, n_out, l_step - l_a,
                                              nodes=PATH_NODES, tol_abs=U_TOL_ABS / EVERY)
            u_resid.append(res)
            u_nodes += nn_used
            guide_cost += nn_used * len(Xg) * active_params()
            full_guide += nn_used * len(Xg) * sum(step_cost(model)) + len(Xg) * fw
            dl_win += l_step - l_a
            for l in range(L):
                if u[l] is not None:
                    u_win[l] += u[l]
            l_step = l_a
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
        out['usefulness_hist_all'] = use_all
    if arm.startswith('freeze'):
        sz = sizes0  # layer shapes never change in freeze arms
        out['frozen_at'] = frozen_at
        out['saving'] = sum(p * (steps - (ft if ft is not None else steps)) for p, ft in zip(sz, frozen_at)) / (P0 * steps)
        out['usefulness_hist'] = use_hist
        out['sched'] = sched
    if use_lca:
        out['dl_hist'] = dl_hist
        ra = np.abs(np.array(u_resid)) if u_resid else np.zeros(1)
        out['u_blocks'] = len(u_resid)
        out['u_resid_max'] = float(ra.max())
        out['u_resid_mean'] = float(ra.mean())
        out['u_nodes_mean'] = u_nodes / max(len(u_resid), 1) * (EVERY if path_mode else 1)  # per 10-step block
        out['u_mode'] = 'path' if path_mode else 'chord'
    full_plain = 3.0 * P0 - sizes0[0]     # per-example forward + backward work of plain training
    bwd_plain = 2.0 * P0 - sizes0[0]
    out['steps_run'] = steps_run
    out['guide_cost_rel'] = guide_cost / (P0 * BS * steps)        # extra weight-gradient work, relative
    out['train_cost_rel'] = train_cost / (P0 * BS * steps)        # train weight-gradient work, relative
    out['saving_bwd_full'] = 1.0 - full_bwd / (bwd_plain * BS * steps)     # weight + activation gradients
    out['saving_total'] = 1.0 - full_train / (full_plain * BS * steps)     # forward + backward
    out['guide_total_rel'] = full_guide / (full_plain * BS * steps)        # usefulness work, same units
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
    for arm in ['plain_full', 'gate', 'scale', 'realloc', 'realloc_rand', 'realloc_inv', 'freeze',
                'realloc_path', 'realloc_inv_path', 'freeze_path']:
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

    # 4) freeze_fixed (bottom-up, pre-registered) and freeze_td (top-down, exploratory): fixed rank-linear
    #    schedules with freeze's mean saving on tuning seeds at freeze's LR
    fr = [r for r in rows if r.get('kind') == 'tune' and r.get('code') == code and r['task'] == task and
          r['arm'] == 'freeze' and r['lr'] == choice['freeze']]
    target = float(np.mean([r['saving'] for r in fr]))
    D = make_data(task, TUNE_SEEDS[0])
    sizes = layer_sizes(C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=0))
    L = len(sizes)
    orders = {'freeze_fixed': list(range(L)), 'freeze_td': list(range(L - 1, -1, -1))}
    for arm, order in orders.items():
        sched, achieved = lin_sched(target, sizes, steps, order)
        for lr in LRS:
            for s in TUNE_SEEDS:
                run(arm, s, lr, steps, extra={'sched': sched})
        best, t2 = _pick_lr(rows, code, task, arm, steps)
        rec.write(kind='choice', task=task, arm=arm, lr=best, steps=steps,
                  extra={'sched': sched, 'target_saving': target, 'achieved_saving': achieved},
                  table={str(k): v for k, v in t2.items()})
        print(f'choice {task} {arm} lr {best} sched {sched} target {target:.4f} achieved {achieved:.4f} '
              f'table {t2}', flush=True)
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


def _ci(a, b, key='test_acc'):
    seeds = sorted(set(a) & set(b))
    return C.paired_ci([100 * (a[s][key] - b[s][key]) for s in seeds])


def _fmt(ci, verdict=None):
    s = f'{ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] {ci["wins"]}/{ci["losses"]}'
    return s + (f' {verdict}' if verdict else '') + f' (n={ci["n"]})'


def report():
    rows = _rows()
    code = C.code_identity(*CODE_PATHS)
    fin = [r for r in rows if r.get('kind') == 'final' and r.get('code') == code]
    other = {r.get('code') for r in rows if r.get('kind') == 'final'} - {code}
    if other:
        print('NOTE: final rows with other code identities ignored:', other)
    print(f'code identity {code}; final rows {len(fin)}; exploratory arms (not pre-registered): {EXPLORATORY_ARMS}')
    for task in ('digits10', 'planted'):
        R = {}
        for r in fin:
            if r['task'] == task:
                R.setdefault(r['arm'], {})[r['seed']] = r
        if not R:
            continue
        ch = _choices(rows, code, task)
        print(f'\n## {task}  (steps {ch["plain_tmg"]["steps"]})\n')
        print('LR tables (mean val acc over tuning seeds, per LR):')
        for arm in ARMS:
            if arm in ch:
                print(f'   {arm}: chosen {ch[arm]["lr"]}; table {ch[arm].get("table")}')
        print('\n| arm | LR | n | val acc % | test acc % | train acc % | guide acc % | params | sec/run | extra work |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for arm in ARMS:
            if arm not in R:
                continue
            rs = [R[arm][s] for s in sorted(R[arm])]
            f = lambda k: 100 * np.mean([r[k] for r in rs])
            print(f'| {arm} | {ch[arm]["lr"]} | {len(rs)} | {f("val_acc"):.2f} | {f("test_acc"):.2f} | '
                  f'{f("train_acc"):.2f} | {f("guide_acc"):.2f} | {np.mean([r["params"] for r in rs]):.0f} | '
                  f'{np.mean([r["sec"] for r in rs]):.1f} | {np.mean([r["guide_cost_rel"] for r in rs]):.3f} |')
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
                ci = _ci(R[arm], R[ref])
                cells.append(_fmt(ci, verdict_gain(ci)))
            print(f'| {arm} | ' + ' | '.join(cells) + ' |')
        for a, b in (('realloc', 'realloc_inv'), ('realloc_inv', 'realloc_rand'), ('freeze', 'freeze_td'),
                     ('freeze_td', 'freeze_fixed'), ('realloc_path', 'realloc_inv_path'),
                     ('realloc_inv_path', 'realloc_rand'), ('realloc_path', 'realloc'), ('realloc_inv_path', 'realloc_inv'),
                     ('freeze_path', 'freeze'), ('freeze_path', 'freeze_td'), ('freeze_path', 'freeze_fixed')):
            if a in R and b in R:
                ci = _ci(R[a], R[b])
                print(f'{a} - {b}: {_fmt(ci, verdict_gain(ci))}')
        # E5a diagnostics
        for arm in ('gate', 'scale', 'randgate'):
            if arm in R:
                rs = list(R[arm].values())
                print(f'{arm}: gated fraction per layer (mean over seeds) '
                      f'{np.round(np.mean([r["gated_frac"] for r in rs], 0), 3).tolist()}'
                      + (f'; mean cos per layer {np.round(np.mean([r["cos_mean"] for r in rs], 0), 3).tolist()}'
                         if 'cos_mean' in rs[0] else ''))
        # usefulness completeness (sum over layers of U vs the measured guide-loss change)
        for arm in ('realloc', 'realloc_inv', 'freeze', 'realloc_path', 'realloc_inv_path', 'freeze_path'):
            if arm in R:
                rs = list(R[arm].values())
                print(f'{arm}: usefulness completeness |sum_l U_l - true dL| per 10-step block: max over runs '
                      f'{max(r["u_resid_max"] for r in rs):.2e}, mean {np.mean([r["u_resid_mean"] for r in rs]):.2e}; '
                      f'quadrature nodes per block mean {np.mean([r["u_nodes_mean"] for r in rs]):.2f}')
        # E5b diagnostics
        for arm in ('realloc', 'realloc_rand', 'realloc_inv', 'realloc_path', 'realloc_inv_path'):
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
        for arm in ('freeze', 'freeze_fixed', 'freeze_td', 'freeze_path'):
            if arm in R:
                rs = [R[arm][s] for s in sorted(R[arm])]
                sv = np.array([r['saving'] for r in rs])
                net = np.array([r['saving'] - r['guide_cost_rel'] for r in rs])
                tot = np.array([r['saving_total'] for r in rs])
                tot_net = np.array([r['saving_total'] - r['guide_total_rel'] for r in rs])
                bwd = np.array([r['saving_bwd_full'] for r in rs])
                ci = _ci(R[arm], R['plain_tmg'])
                fa = np.array([[(f if f is not None else -1) for f in r['frozen_at']] for r in rs])
                print(f'{arm}: saving (weight-gradient units) mean {sv.mean():.3f} (min {sv.min():.3f}, max {sv.max():.3f}); '
                      f'net of usefulness work {net.mean():.3f}; full backward saving {bwd.mean():.3f}; '
                      f'total (fwd+bwd) saving {tot.mean():.3f}, net {tot_net.mean():.3f}; SGD steps run mean '
                      f'{np.mean([r["steps_run"] for r in rs]):.0f}')
                print(f'   vs plain_tmg {_fmt(ci)} -> compute mark {verdict_compute(sv.mean(), ci)}; '
                      f'net-saving mark {verdict_compute(net.mean(), ci)}; total-net mark {verdict_compute(tot_net.mean(), ci)}')
                print(f'   frozen_at per layer (median over seeds, -1 = never): '
                      f'{np.median(fa, 0).astype(int).tolist()}; min {fa.min(0).tolist()} max {fa.max(0).tolist()}')
                if arm in ('freeze', 'freeze_path'):
                    first = np.array([[1 if f == 200 else 0 for f in r['frozen_at']] for r in rs])
                    print(f'   fraction of seeds frozen at the first check (step 200), per layer {first.mean(0).tolist()}')
    return 0


# ----------------------------------------------------------------------------- smoke

def smoke():
    rec = C.Recorder(NAME + '_smoke', CODE_PATHS)
    ok = True
    # (1) completeness of the line-integral usefulness on two real blocks per task (start and step 300)
    for task in ('digits10', 'planted'):
        D = make_data(task, 0)
        n_out = D['n_out']
        Xg, yg = D['Xtr'][D['guide']], D['ytr'][D['guide']]
        m = C.MLP(D['d_in'], WIDTHS, n_out, seed=0)
        opt = make_opt(m, 0.03)
        b = C.Batches(len(D['Xtr']), BS, 0, idx=D['tmg'])
        shapes = [(Lr.out_features, Lr.in_features) for Lr in m.layers]
        done = 0
        for start in (0, 300):
            if start > done:
                C.sgd_steps(m, D['Xtr'], D['ytr'], n_out, b, start - done, 0.03, opt=opt)
            done = start + 10
            th0 = flat_layers(m)
            with torch.no_grad():
                L0 = float(C.loss_fn(m(Xg), yg, n_out))
            g0 = layer_grads(m, Xg, yg, n_out)
            C.sgd_steps(m, D['Xtr'], D['ytr'], n_out, b, 10, 0.03, opt=opt)
            th1 = flat_layers(m)
            with torch.no_grad():
                L1 = float(C.loss_fn(m(Xg), yg, n_out))
            g1 = layer_grads(m, Xg, yg, n_out)
            u, res, nn_used = line_usefulness(th0, th1, shapes, [True] * 5, Xg, yg, n_out, L0 - L1)
            trap = [-float(0.5 * (a + c) @ (e - d)) for a, c, d, e in zip(g0, g1, th0, th1)]
            # independent reference: 256-point straight-line integral
            gx, gw = np.polynomial.legendre.leggauss(256)
            ref = [0.0] * 5
            for x, w in zip(0.5 * (gx + 1), 0.5 * gw):
                gs = grads_at([a + float(x) * (c - a) for a, c in zip(th0, th1)], shapes, [True] * 5, Xg, yg, n_out)
                for l in range(5):
                    ref[l] += -float(w) * float(gs[l] @ (th1[l] - th0[l]))
            err = max(abs(a - c) for a, c in zip(u, ref))
            print(f'[U] {task} block {start}-{start + 10}: true dL {L0 - L1:+.5f}; sum U(line) {sum(u):+.5f} '
                  f'(resid {res:+.1e}, nodes {nn_used}); sum U(v1 trapezoid) {sum(trap):+.5f}; per-layer max |line - '
                  f'256pt| {err:.1e}', flush=True)
            ok &= abs(res) <= U_TOL_ABS + U_TOL_REL * abs(L0 - L1) and err <= 0.01 * sum(abs(v) for v in ref) + 1e-4
    # (2) grads_at equals autograd on the module
    D = make_data('planted', 1)
    m = C.MLP(D['d_in'], WIDTHS, 1, seed=1)
    Xg, yg = D['Xtr'][D['guide']], D['ytr'][D['guide']]
    g_mod = layer_grads(m, Xg, yg, 1)
    g_fun = grads_at(flat_layers(m), [(Lr.out_features, Lr.in_features) for Lr in m.layers], [True] * 5, Xg, yg, 1)
    e = max(float((a - c).abs().max()) for a, c in zip(g_mod, g_fun))
    print(f'[U] grads_at vs module autograd max |diff| {e:.1e}', flush=True)
    ok &= e < 1e-6
    # (3) every arm runs
    for task in ('digits10', 'planted'):
        D = make_data(task, 0)
        sizes = layer_sizes(C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=0))
        print(task, 'train', len(D['Xtr']), 'guide', len(D['guide']), 'tmg', len(D['tmg']),
              'val', len(D['Xva']), 'test', len(D['Xte']), 'layer sizes', sizes, flush=True)
        assert len(set(D['guide'].tolist()) & set(D['tmg'].tolist())) == 0
        for arm in ARMS:
            extra = {'p_off': [0.3] * 5} if arm == 'randgate' else None
            if arm == 'freeze_fixed':
                extra = {'sched': lin_sched(0.5, sizes, 600, list(range(5)))[0]}
            if arm == 'freeze_td':
                extra = {'sched': lin_sched(0.5, sizes, 600, list(range(4, -1, -1)))[0]}
            r = train(task, arm, 0, 0.03, 600, extra, eval_at=(300, 600))
            rec.write(kind='smoke', task=task, arm=arm, seed=0, lr=0.03, steps=600, extra=extra, **r)
            keys = ('val_acc', 'train_acc', 'widths', 'params', 'sec', 'guide_cost_rel', 'train_cost_rel',
                    'saving_total', 'steps_run')
            print(arm, {k: r[k] for k in keys}, {k: r[k] for k in ('gated_frac', 'n_moves', 'saving', 'frozen_at',
                                                                    'sched', 'u_resid_max', 'u_nodes_mean')
                                                if k in r}, flush=True)
            if arm.startswith('freeze'):
                ok &= abs(r['train_cost_rel'] + r['saving'] - 1) < 1e-9
            if arm == 'plain_tmg':
                ok &= abs(r['saving_total']) < 1e-9 and abs(r['saving_bwd_full']) < 1e-9
    # (4) function preservation of add_neurons, and mean-replacement of remove_neurons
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
    rebuild_opt(m, bufs, [0.03] * 5)
    print('add_neurons max |output change| =', err, 'widths', [L.out_features for L in m.layers[:-1]], flush=True)
    ok &= err < 1e-5
    remove_neurons(m, bufs, 1, 4, D['Xtr'])
    rebuild_opt(m, bufs, [0.03] * 5)
    with torch.no_grad():
        o2 = m(D['Xva'])
    print('remove_neurons mean |output change| =', float((o2 - o0).abs().mean()), 'mean |output| =',
          float(o0.abs().mean()), 'widths', [L.out_features for L in m.layers[:-1]], flush=True)
    # (5) the fixed schedules are not degenerate at the savings E5c reaches
    sz = [3120, 2352, 2352, 2352, 490]
    for tgt in (0.1, 0.5, 0.8, 0.9, 0.93, 0.95):
        bu, sb = lin_sched(tgt, sz, 3000, list(range(5)))
        td, st = lin_sched(tgt, sz, 3000, list(range(4, -1, -1)))
        print(f'target {tgt}: bottom-up {bu} ({sb:.4f}); top-down {td} ({st:.4f})', flush=True)
        ok &= min(bu) > 0 and min(td) > 0 and abs(sb - tgt) < 0.02 and abs(st - tgt) < 0.02
    print('SMOKE', 'PASS' if ok else 'FAIL', flush=True)
    return 0 if ok else 3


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
