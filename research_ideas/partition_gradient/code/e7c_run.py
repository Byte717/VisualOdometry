"""E7c (SPEC_E7.md): choose the low-rank part with gradients before training (small from the start).

Model of every LoRA arm, per layer l: W_l = W0_l + U_l V_l, where W0_l is the frozen seeded start of
common.MLP(d_in, [64] * 5, n_out, seed=s) (the same W0 as the E6 nets), U_l is m x r_l, V_l is r_l x n
(trainable, fp32) and the biases are trainable and start at 0. Training stream common.Batches(n, 64, s),
SGD with momentum 0.9 (common.sgd_steps).

Budget (values): w_s = the largest equal width of 5 hidden layers whose weight values are
<= beta x (weight values of the dense 5 x 64 net); every LoRA arm keeps sum_l r_l (m_l + n_l) <= the
weight values of that small-dense net. beta in {0.05, 0.1}.

Arms: small-dense, lora-u, lora-u-beta, lora-galloc, lora-ginit, lora-gboth, warm-proj (SPEC_E7 E7c, pre-registered),
and the post-hoc reference seed+kfac-dW (greedy) from base nets made with e6c_kfac.train_record.
Exploratory arms (not pre-registered, added after a smoke test; see RESULT_E7c.md):
  warm-proj-bal   as warm-proj, but each component's factors are rescaled so that |u_k| = |v_k| (same product U V,
                  same stored values); the specified split U = B^-1 P Sigma^1/2, V = Sigma^1/2 Q^T A^-1 is badly
                  unbalanced (|U| ~ 100-300, |V| ~ 0.02 on digits10) and diverged in the smoke test.
  lora-gboth-nat  as lora-gboth, but the start gradient is whitened as a gradient, N = B^-1 G A^-1 (the K-FAC
                  natural-gradient form), instead of B G A; ranks greedy on N's spectrum, V rows = q_k^T A^-1.

Usage (from code/):
  e7c_run.py tune <set> <shard> <nshards>    grid on tuning seeds 100-102 (val only); set = primary | expl
  e7c_run.py final <set> <shard> <nshards>   picked recipe on final seeds 0-9 (val and test)
  e7c_run.py ref                       post-hoc reference + reproduction checks against E6c / E6d
  e7c_run.py check                     checkpoint-equivalence checks (a 4000-step run equals step 4000 of 8000)
"""
import itertools
import math
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C
from e6c_kfac import picked_recipes, sqrt_pair, train_record
from e6d_alloc import evaluate_ranks, greedy

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_PATHS = [os.path.join(HERE, f) for f in ('e7c_run.py', 'common.py', 'e6c_kfac.py', 'e6d_alloc.py')]

TASKS = ['digits10', 'planted', 'global']
BETAS = [0.05, 0.1]
TUNE, FINAL = [100, 101, 102], list(range(10))
LORA_ARMS = ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth']
ARMS = ['small-dense'] + LORA_ARMS + ['warm-proj']
EXPL_ARMS = ['warm-proj-bal', 'lora-gboth-nat']
GRID_LR = {'small-dense': [0.01, 0.03, 0.1]}
GRID_STEPS = {'small-dense': [2000, 4000, 8000]}
LR_LORA, STEPS_LORA = [0.003, 0.01, 0.03, 0.1], [4000, 8000]
N_STAT_BATCHES = 50
WARM_FRAC = 0.1


def grid(arm):
    return GRID_LR.get(arm, LR_LORA), GRID_STEPS.get(arm, STEPS_LORA)


# ----------------------------------------------------------------------------- budget

def dense_dims(D, width=64):
    return [D['d_in']] + [width] * 5 + [D['n_out']]


def weight_values(dims):
    return sum(a * b for a, b in zip(dims[:-1], dims[1:]))


def small_width(D, beta):
    cap = beta * weight_values(dense_dims(D))
    w = 1
    while weight_values(dense_dims(D, w + 1)) <= cap:
        w += 1
    return w


def layer_shapes(D):
    d = dense_dims(D)
    return [(b, a) for a, b in zip(d[:-1], d[1:])]  # weight of layer l is m x n = out x in


def budget_values(D, beta):
    return weight_values(dense_dims(D, small_width(D, beta)))


def uniform_ranks(D, budget):
    shapes = layer_shapes(D)
    best = None
    for k in range(1, 201):  # rho = 0.005 k, k = 1..200 (rho up to 1)
        rho = round(0.005 * k, 3)
        ranks = [max(1, round(rho * min(m, n))) for m, n in shapes]
        cost = sum(r * (m + n) for r, (m, n) in zip(ranks, shapes))
        if cost <= budget:
            best = (rho, ranks, cost)
    return best


def costs_caps(D):
    shapes = layer_shapes(D)
    return [m + n for m, n in shapes], [min(m, n) for m, n in shapes]


# ----------------------------------------------------------------------------- start statistics

def start_stats(D, seed, nb=N_STAT_BATCHES):
    """At W0 (no update): G_l = mean over nb batches of the gradient of the mean loss; S_h, S_g as in
    e6c_kfac.train_record (per-example output gradients), from the stream Batches(n, 64, 3000 + seed)."""
    m = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    G = [torch.zeros(L.out_features, L.in_features, dtype=torch.float64) for L in m.layers]
    cnt = [0] * len(m.layers)
    hs = []
    for i, L in enumerate(m.layers):
        def fwd(mod, inp, out, i=i):
            h = inp[0].detach().double()
            Sh[i] += h.T @ h

        def bwd(mod, gin, gout, i=i):
            d = gout[0].detach().double()
            d = d.reshape(d.shape[0], -1) * d.shape[0]
            Sg[i] += d.T @ d
            cnt[i] += d.shape[0]
        hs += [L.register_forward_hook(fwd), L.register_full_backward_hook(bwd)]
    bat = C.Batches(len(D['Xtr']), 64, 3000 + seed)
    for _ in range(nb):
        b = next(bat)
        m.zero_grad(set_to_none=True)
        C.loss_fn(m(D['Xtr'][b]), D['ytr'][b], D['n_out']).backward()
        for i, L in enumerate(m.layers):
            G[i] += L.weight.grad.detach().double()
    for h in hs:
        h.remove()
    # check: no update applied
    assert all(torch.equal(L.weight, w) for L, w in zip(m.layers, W0))
    return W0, [g / nb for g in G], [s / c for s, c in zip(Sh, cnt)], [s / c for s, c in zip(Sg, cnt)]


# ----------------------------------------------------------------------------- models

class LoRANet(nn.Module):
    def __init__(self, W0, Us, Vs, biases, use_beta=False):
        super().__init__()
        self.nL = len(W0)
        for i, w in enumerate(W0):
            self.register_buffer(f'W0_{i}', w.detach().clone())
        self.U = nn.ParameterList([nn.Parameter(u.detach().clone().float()) for u in Us])
        self.V = nn.ParameterList([nn.Parameter(v.detach().clone().float()) for v in Vs])
        self.b = nn.ParameterList([nn.Parameter(b.detach().clone().float()) for b in biases])
        self.use_beta = use_beta
        if use_beta:
            self.beta = nn.ParameterList([nn.Parameter(torch.ones(())) for _ in range(self.nL)])

    def weight(self, i):
        w0 = getattr(self, f'W0_{i}')
        if self.use_beta:
            w0 = self.beta[i] * w0
        return w0 + self.U[i] @ self.V[i]

    def forward(self, x):
        for i in range(self.nL):
            x = F.linear(x, self.weight(i), self.b[i])
            if i < self.nL - 1:
                x = F.relu(x)
        return x.squeeze(-1) if x.shape[-1] == 1 else x

    def stored_values(self):
        n = sum(u.numel() + v.numel() for u, v in zip(self.U, self.V))
        return n + (self.nL if self.use_beta else 0)

    def n_bias(self):
        return sum(b.numel() for b in self.b)


def he_V(ranks, shapes, seed):
    g = torch.Generator().manual_seed(50_000 + seed)
    Vs = []
    for r, (m, n) in zip(ranks, shapes):
        bound = math.sqrt(6.0 / n)
        Vs.append(torch.empty(r, n).uniform_(-bound, bound, generator=g))
    return Vs


def grad_V(ranks, Ms, metric):
    """Rows of V = q_k^T A^-1 (q_k: top right singular vectors of the whitened start gradient), norm sqrt(2)."""
    Vs = []
    for r, M, ((A, Ai), _) in zip(ranks, Ms, metric):
        _, _, Vh = torch.linalg.svd(M, full_matrices=False)
        V = Vh[:r] @ Ai
        V = V / V.norm(dim=1, keepdim=True) * math.sqrt(2.0)
        Vs.append(V.float())
    return Vs


def build(arm, D, seed, beta, lr=None, steps=None):
    """Returns (model, batches, train_steps, info). For warm-proj the warm-up is run here."""
    shapes = layer_shapes(D)
    costs, caps = costs_caps(D)
    budget = budget_values(D, beta)
    info = {'budget': budget}
    if arm == 'small-dense':
        w = small_width(D, beta)
        m = C.MLP(D['d_in'], [w] * 5, D['n_out'], seed=seed)
        info.update(width=w, stored=sum(L.weight.numel() for L in m.layers),
                    n_bias=sum(L.bias.numel() for L in m.layers), n_trainable=C.n_params(m))
        return m, C.Batches(len(D['Xtr']), 64, seed), steps, info
    if arm in ('warm-proj', 'warm-proj-bal'):
        wsteps = int(round(WARM_FRAC * steps))
        mw, W0, Sh, Sg = train_record(D, [64] * 5, lr, wsteps, seed)
        info['warm_steps'] = wsteps
        info['warm_val'] = C.evaluate(mw, D['Xva'], D['yva'], D['n_out'])[0]
        dWs = [(L.weight.detach() - w0).double() for L, w0 in zip(mw.layers, W0)]
        if not all(torch.isfinite(d).all() for d in dWs):
            raise FloatingPointError('warm-up diverged (non-finite weights)')
        metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
        Ms = [B @ d @ A for d, ((A, _), (B, _)) in zip(dWs, metric)]
        svds = [torch.linalg.svd(M, full_matrices=False) for M in Ms]
        ranks = greedy([S for _, S, _ in svds], costs, caps, budget)
        Us, Vs = [], []
        for r, (P, S, Qh), ((A, Ai), (B, Bi)) in zip(ranks, svds, metric):
            sq = S[:r].sqrt()
            u, v = Bi @ (P[:, :r] * sq), (sq[:, None] * Qh[:r]) @ Ai
            if arm == 'warm-proj-bal':  # |u_k| = |v_k|, product unchanged
                c = (v.norm(dim=1) / u.norm(dim=0)).sqrt()
                u, v = u * c, v / c[:, None]
            Us.append(u)
            Vs.append(v)
        info['factor_norms'] = [[round(float(u.norm()), 4), round(float(v.norm()), 4)] for u, v in zip(Us, Vs)]
        biases = [L.bias.detach().clone() for L in mw.layers]  # warm-up biases are kept (stored in full)
        net = LoRANet(W0, Us, Vs, biases)
        info['proj_val'] = C.evaluate(net, D['Xva'], D['yva'], D['n_out'])[0]
        bat = C.Batches(len(D['Xtr']), 64, seed)
        for _ in range(wsteps):  # continue the same training stream after the warm-up
            next(bat)
        info.update(ranks=ranks, stored=net.stored_values(), n_bias=net.n_bias(), n_trainable=C.n_params(net),
                    dense_steps=wsteps, lowrank_steps=steps - wsteps)
        return net, bat, steps - wsteps, info
    m0 = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m0.layers]
    biases = [torch.zeros(m) for m, _ in shapes]
    if arm in ('lora-u', 'lora-u-beta', 'lora-ginit'):
        rho, ranks, _ = uniform_ranks(D, budget)
        info['rho'] = rho
    if arm in ('lora-galloc', 'lora-ginit', 'lora-gboth', 'lora-gboth-nat'):
        _, G, Sh, Sg = start_stats(D, seed)
        metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
        if arm == 'lora-gboth-nat':
            Ms = [Bi @ g @ Ai for g, ((_, Ai), (_, Bi)) in zip(G, metric)]
        else:
            Ms = [B @ g @ A for g, ((A, _), (B, _)) in zip(G, metric)]
        if arm in ('lora-galloc', 'lora-gboth', 'lora-gboth-nat'):
            ranks = greedy([torch.linalg.svdvals(M) for M in Ms], costs, caps, budget)
    if arm in ('lora-ginit', 'lora-gboth', 'lora-gboth-nat'):
        Vs = grad_V(ranks, Ms, metric)
    else:
        Vs = he_V(ranks, shapes, seed)
    Us = [torch.zeros(m, r) for r, (m, _) in zip(ranks, shapes)]
    net = LoRANet(W0, Us, Vs, biases, use_beta=(arm == 'lora-u-beta'))
    info.update(ranks=ranks, stored=net.stored_values(), n_bias=net.n_bias(), n_trainable=C.n_params(net))
    return net, C.Batches(len(D['Xtr']), 64, seed), steps, info


def finite(model):
    return all(torch.isfinite(p).all() for p in model.parameters())


def check_budget(info):
    if info['stored'] > info['budget']:
        raise AssertionError(f"stored {info['stored']} > budget {info['budget']}")


# ----------------------------------------------------------------------------- runs

def run_tune(rec, task, beta, arm):
    lrs, steps_list = grid(arm)
    for lr in lrs:
        if arm.startswith('warm-proj'):  # warm-up length depends on the steps: separate runs
            plans = [(st, [st]) for st in steps_list]
        else:  # constant lr, same stream: the shorter runs are prefixes of the longest one
            plans = [(max(steps_list), sorted(steps_list))]
        for total, cps in plans:
            for s in TUNE:
                D = C.TASKS[task](s)
                t0 = time.time()
                base = dict(kind='tune', task=task, beta=beta, arm=arm, lr=lr, seed=s)
                try:
                    model, bat, nsteps, info = build(arm, D, s, beta, lr=lr, steps=total)
                    check_budget(info)
                    offset = total - nsteps  # warm-up steps already done (warm-proj)
                    marks = {c - offset: c for c in cps}
                    out = {}

                    def hook(i, mm):
                        if (i + 1) in marks:
                            out[marks[i + 1]] = C.evaluate(mm, D['Xva'], D['yva'], D['n_out'])

                    C.sgd_steps(model, D['Xtr'], D['ytr'], D['n_out'], bat, nsteps, lr, hook=hook)
                    for c in cps:
                        va, vl = out[c]
                        rec.write(**base, steps=c, val=va, val_loss=vl, diverged=not math.isfinite(vl),
                                  run_steps=total, wall_s=round(time.time() - t0, 2), **info)
                except Exception as e:  # recorded, never dropped
                    for c in cps:
                        rec.write(**base, steps=c, val=None, error=f'{type(e).__name__}: {e}')
        print(task, beta, arm, 'lr', lr, 'done', flush=True)


def tune_jobs(which='primary'):
    arms = ARMS if which == 'primary' else EXPL_ARMS
    return [(t, b, a) for b in BETAS for t in TASKS for a in arms]


def job_cost(arm, steps=None):
    """Rough cost in training steps (for balancing the shards only)."""
    lrs, sts = grid(arm)
    if steps is not None:
        return steps * len(FINAL)
    if arm.startswith('warm-proj'):
        return len(lrs) * sum(sts) * len(TUNE)
    return len(lrs) * max(sts) * len(TUNE) * (0.5 if arm == 'small-dense' else 1.0)


def shard_of(jobs, costs, nsh):
    """Deterministic longest-processing-time assignment of jobs to shards."""
    load, out = [0.0] * nsh, {}
    for j in sorted(range(len(jobs)), key=lambda j: (-costs[j], j)):
        k = min(range(nsh), key=lambda k: (load[k], k))
        out[j] = k
        load[k] += costs[j]
    return out


def picks(which='primary'):
    """Picked (lr, steps) per (task, beta, arm): best mean val over tuning seeds; ties -> first in grid order."""
    rows = []
    for f in sorted(os.listdir(C.RESULTS)):
        if f.startswith('e7c_tune') and f.endswith('.jsonl'):
            rows += C.read_jsonl(f[:-6])
    out = {}
    for t, b, a in tune_jobs(which):
        lrs, sts = grid(a)
        best, bv = None, -1.0
        for lr, st in itertools.product(lrs, sts):
            v = [r['val'] for r in rows if r['task'] == t and r['beta'] == b and r['arm'] == a and r['lr'] == lr
                 and r['steps'] == st]
            if len(v) != len(TUNE):
                raise RuntimeError(f'missing tuning rows {t} {b} {a} {lr} {st}: {len(v)}')
            mv = float(np.mean([x if x is not None else 0.0 for x in v]))
            if mv > bv:
                best, bv = (lr, st), mv
        out[(t, b, a)] = (best[0], best[1], bv)
    return out


def run_final(rec, task, beta, arm, pk):
    lr, steps, tv = pk
    for s in FINAL:
        D = C.TASKS[task](s)
        t0 = time.time()
        base = dict(kind='final', task=task, beta=beta, arm=arm, lr=lr, steps=steps, tune_val=tv, seed=s)
        try:
            model, bat, nsteps, info = build(arm, D, s, beta, lr=lr, steps=steps)
            check_budget(info)
            C.sgd_steps(model, D['Xtr'], D['ytr'], D['n_out'], bat, nsteps, lr)
            va, vl = C.evaluate(model, D['Xva'], D['yva'], D['n_out'])
            te, tl = C.evaluate(model, D['Xte'], D['yte'], D['n_out'])
            rec.write(**base, val=va, val_loss=vl, test=te, test_loss=tl,
                      diverged=not (math.isfinite(vl) and finite(model)), wall_s=round(time.time() - t0, 2), **info)
        except Exception as e:
            rec.write(**base, val=None, test=None, error=f'{type(e).__name__}: {e}')
    print(task, beta, arm, 'final done', pk, flush=True)


def run_ref(rec):
    """Post-hoc seed+kfac-dW, greedy, at the same values budget, from E6a's recipes (e6c_kfac.train_record).
    Built-in checks: the full net reproduces E6c's 'full' rows; greedy at E6d's rho budgets reproduces E6d's
    kfac-greedy rows."""
    recipes = picked_recipes()
    e6c = {(r['task'], r['seed']): r for r in C.read_jsonl('e6c_kfac') if r.get('kind') == 'full'}
    e6d = {(r['task'], r['seed'], r['rho']): r for r in C.read_jsonl('e6d_alloc') if r['arm'] == 'kfac-greedy'}
    for task in TASKS:
        lr, steps, _ = recipes[task]
        for s in FINAL:
            D = C.TASKS[task](s)
            t0 = time.time()
            m, W0, Sh, Sg = train_record(D, [64] * 5, lr, steps, s)
            fva = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
            fte = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
            ref = e6c[(task, s)]
            rec.write(kind='check', name='ref_full_equals_e6c', task=task, seed=s,
                      ok=(fte == ref['test'] and fva == ref['val']), test=fte, e6c_test=ref['test'])
            costs, caps = costs_caps(D)
            metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
            dWs = [(L.weight.detach() - w0).double() for L, w0 in zip(m.layers, W0)]
            spec = [torch.linalg.svdvals(B @ d @ A) for d, ((A, _), (B, _)) in zip(dWs, metric)]
            for rho in (0.05, 0.1):
                b6 = sum(max(1, round(rho * c)) * k for c, k in zip(caps, costs))
                rk = greedy(spec, costs, caps, b6)
                va, te = evaluate_ranks(m, W0, rk, D, metric=metric)
                e = e6d[(task, s, rho)]
                rec.write(kind='check', name='ref_greedy_equals_e6d', task=task, seed=s, rho=rho,
                          ok=(rk == e['ranks'] and va == e['val'] and te == e['test']), test=te, e6d_test=e['test'],
                          ranks=rk, e6d_ranks=e['ranks'])
            for beta in BETAS:
                budget = budget_values(D, beta)
                rk = greedy(spec, costs, caps, budget)
                stored = sum(r * k for r, k in zip(rk, costs))
                va, te = evaluate_ranks(m, W0, rk, D, metric=metric)
                rec.write(kind='final', task=task, beta=beta, arm='ref-seed+kfac-dW', seed=s, lr=lr, steps=steps,
                          ranks=rk, stored=stored, budget=budget, n_bias=sum(L.bias.numel() for L in m.layers),
                          val=va, test=te, full_val=fva, full_test=fte, diverged=False,
                          wall_s=round(time.time() - t0, 2))
            print('ref', task, s, flush=True)


def run_check(rec):
    """A run of k steps equals step k of a longer run (constant lr, same stream): justifies reading the
    shorter grid points as checkpoints of the longest run."""
    cases = [('planted', 0.1, 'lora-u', 0.03, 4000, 8000), ('digits10', 0.05, 'lora-gboth', 0.03, 4000, 8000),
             ('digits10', 0.05, 'lora-gboth', 0.1, 4000, 8000), ('global', 0.1, 'small-dense', 0.1, 2000, 4000)]

    def same_t(a, b):  # bit-exact, NaN == NaN (a diverged run must diverge identically)
        return a.shape == b.shape and bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())

    def same_f(a, b):
        return a == b or (math.isnan(a) and math.isnan(b))
    for task, beta, arm, lr, short, long_ in cases:
        s = TUNE[0]
        D = C.TASKS[task](s)
        m1, b1, n1, _ = build(arm, D, s, beta, lr=lr, steps=short)
        C.sgd_steps(m1, D['Xtr'], D['ytr'], D['n_out'], b1, n1, lr)
        p_short = [p.detach().clone() for p in m1.parameters()]
        m2, b2, n2, _ = build(arm, D, s, beta, lr=lr, steps=long_)
        snap = {}

        def hook(i, mm):
            if i + 1 == short:
                snap['p'] = [p.detach().clone() for p in mm.parameters()]
                snap['v'] = C.evaluate(mm, D['Xva'], D['yva'], D['n_out'])
        C.sgd_steps(m2, D['Xtr'], D['ytr'], D['n_out'], b2, n2, lr, hook=hook)
        same = all(same_t(a, b) for a, b in zip(p_short, snap['p']))
        v1 = C.evaluate(m1, D['Xva'], D['yva'], D['n_out'])
        ok = bool(same and same_f(v1[0], snap['v'][0]) and same_f(v1[1], snap['v'][1]))
        rec.write(kind='check', name='checkpoint_equals_short_run', task=task, beta=beta, arm=arm, lr=lr,
                  short=short, long=long_, seed=s, ok=ok, val_short=v1[0], val_ckpt=snap['v'][0],
                  diverged=not math.isfinite(v1[1]))
        print('check', task, arm, same, v1, snap['v'], flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    mode = argv[1]
    if mode == 'tune':
        which, shard, nsh = argv[2], int(argv[3]), int(argv[4])
        rec = C.Recorder(f'e7c_tune_{which}_s{shard}', CODE_PATHS)
        jobs = tune_jobs(which)
        sh = shard_of(jobs, [job_cost(a) for _, _, a in jobs], nsh)
        for j, (t, b, a) in enumerate(jobs):
            if sh[j] == shard:
                run_tune(rec, t, b, a)
    elif mode == 'final':
        which, shard, nsh = argv[2], int(argv[3]), int(argv[4])
        rec = C.Recorder(f'e7c_final_{which}_s{shard}', CODE_PATHS)
        pk = picks(which)
        jobs = tune_jobs(which)
        sh = shard_of(jobs, [job_cost(a, pk[jb][1]) for jb, (_, _, a) in zip(jobs, jobs)], nsh)
        for j, (t, b, a) in enumerate(jobs):
            if sh[j] == shard:
                run_final(rec, t, b, a, pk[(t, b, a)])
    elif mode == 'ref':
        run_ref(C.Recorder('e7c_ref', CODE_PATHS))
    elif mode == 'check':
        run_check(C.Recorder('e7c_check', CODE_PATHS))
    elif mode == 'info':
        for t in TASKS:
            D = C.TASKS[t](0)
            for b in BETAS:
                bud = budget_values(D, b)
                print(t, b, 'dense', weight_values(dense_dims(D)), 'w_s', small_width(D, b), 'budget', bud,
                      'uniform', uniform_ranks(D, bud))
    else:
        raise SystemExit(f'unknown mode {mode}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
