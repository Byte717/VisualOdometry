"""E9 (SPEC_E9.md): equal bytes with every pipeline's weight decay tuned, the small dense rival included.

Library module, shared by e9_run.py, e9_test_bytes.py and e9_analyze.py. It reuses
- e7a_sweep.train_record_wd (base nets: SGD momentum 0.9, coupled L2 decay, K-FAC moments over the last 30%),
- e7b_lib (budget, greedy allocator, whitened SVD, balanced factors, bias bytes, per-row int8),
- e8b_lib (b-bit component bytes, b-bit quantisation, the refit of V, layer_factors),
- e8a_run.aT_sgd (the data-free coefficient a_T of W_0 in W_T),
and adds the byte accounting of SPEC_E9 section 1, the three arms of section 2, the small-rival trainer of
section 3 (coupled L2 decay) and the selection rule of section 4.

Accountings (SPEC_E9 section 1)
- 'all' (primary): every stored byte counts. Arms: seed (8 bytes, seed arms only) + factor bytes at b bits
  + fp32 biases of the 5 x 64 net (4 bytes per bias value) + one byte per layer for its rank r_l.
  Small rivals: weights (fp32, or int8 + one fp32 scale per row) + fp32 biases.
- 'weights' (secondary, E7b's): biases and rank bytes not counted. Arms: seed + factor bytes. Small rivals:
  weight bytes only (E7b's small_dense_width / small_dense_q8_width).
Budget = floor(beta x 4 x sum_l m_l n_l) of the dense 5 x 64 net (e7b_lib.budget_bytes).

Global hyperparameters that set the decoder (the bit width b, the small width w, the recipe that gives a_T)
are one number per net and are not counted in either accounting.
"""
import copy
import math

import numpy as np
import torch

import common as C
import e7b_lib as E
import e8b_lib as Q
from e6c_kfac import picked_recipes, sqrt_pair
from e7a_sweep import train_record_wd
from e8a_run import aT_sgd

TUNE, FINAL = [100, 101, 102], list(range(10))
TASKS = ['digits10', 'planted', 'global']
LAMS = [0.0, 1e-3, 1e-2, 3e-2]
ARMS = ['W-q', 'seed-q', 'seedA-q']
SEED_ARMS = ['seed-q', 'seedA-q']
BITS9 = [3, 4, 8]
BETAS9 = [1 / 32, 0.05, 0.1]
ACCTS = ['all', 'weights']
RANK_META_BYTES = 1
KINDS = ['small', 'small-q8']
SM_LRS = [0.01, 0.03, 0.1]
SM_STEPS = [2000, 4000, 8000]
MU = 0.9
DEPTH = 5
NEAR_TIE_PTS = 0.1  # near-tie: within 0.1 accuracy points of the pick's mean val


def bname(beta):
    return E.BETA_NAMES[beta]


def task_info(task):
    D = C.TASKS[task](0)
    return D['d_in'], D['n_out']


def base_shapes(task):
    d_in, n_out = task_info(task)
    return E.mlp_shapes(d_in, [64] * DEPTH, n_out)


# ----------------------------------------------------------------------------- bytes: arms

def arm_seed_bytes(arm):
    """W-q truncates W itself (base 0): no seed stored."""
    return 0 if arm == 'W-q' else E.SEED_BYTES


def arm_overheads(shapes, arm, acct):
    """(seed bytes, bias bytes counted, rank-metadata bytes counted) of one arm in one accounting."""
    seed = arm_seed_bytes(arm)
    if acct == 'all':
        return seed, E.bias_bytes(shapes), RANK_META_BYTES * len(shapes)
    if acct == 'weights':
        return seed, 0, 0
    raise ValueError(acct)


def arm_avail(shapes, beta, arm, acct):
    """(budget, seed, bias, meta, bytes left for factors)."""
    budget = E.budget_bytes(shapes, beta)
    seed, bias, meta = arm_overheads(shapes, arm, acct)
    return budget, seed, bias, meta, budget - seed - bias - meta


def factor_bytes(shapes, ranks, b):
    return int(sum(r * Q.component_bytes(m, n, b) for r, (m, n) in zip(ranks, shapes)))


def arm_bytes(shapes, ranks, b, arm, acct):
    seed, bias, meta = arm_overheads(shapes, arm, acct)
    return seed + factor_bytes(shapes, ranks, b) + bias + meta


# ----------------------------------------------------------------------------- bytes: small rivals

def small_bytes(d_in, n_out, w, kind, acct, depth=DEPTH):
    """Stored bytes of a small rival of width w.
    small: 4 bytes per weight; small-q8: 1 byte per weight + one fp32 scale per row (rows = sum_l m_l);
    'all' adds 4 bytes per bias value (one per row)."""
    shapes = E.mlp_shapes(d_in, [w] * depth, n_out)
    nw = E.dense_weight_values(shapes)
    rows = sum(m for m, _ in shapes)
    if kind == 'small':
        wb = 4 * nw
    elif kind == 'small-q8':
        wb = nw + 4 * rows
    else:
        raise ValueError(kind)
    if acct == 'all':
        return wb + 4 * rows
    if acct == 'weights':
        return wb
    raise ValueError(acct)


def small_width(d_in, n_out, budget, kind, acct, depth=DEPTH):
    """Largest equal width w >= 0 whose bytes fit the budget."""
    w = 0
    while small_bytes(d_in, n_out, w + 1, kind, acct, depth) <= budget:
        w += 1
    return w


def small_params(d_in, n_out, w, depth=DEPTH):
    shapes = E.mlp_shapes(d_in, [w] * depth, n_out)
    return E.dense_weight_values(shapes) + sum(m for m, _ in shapes)


# ----------------------------------------------------------------------------- base nets

class BaseNet:
    """A 5 x 64 net trained with train_record_wd at the task recipe and decay lam."""

    def __init__(self, task, lam, seed, D=None, cache=None):
        self.task, self.lam, self.seed = task, lam, seed
        self.D = D if D is not None else C.TASKS[task](seed)
        eta, steps, _ = picked_recipes()[task]
        self.lr, self.steps = eta, steps
        import time
        t0 = time.time()
        m, W0, Sh, Sg = train_record_wd(self.D, [64] * DEPTH, eta, steps, seed, lam)
        self.train_s = time.time() - t0
        self.m = m
        self.shell = copy.deepcopy(m)
        self.shapes = [tuple(L.weight.shape) for L in m.layers]
        self.W = [L.weight.detach().double().clone() for L in m.layers]
        self.W0 = [w.double().clone() for w in W0]
        self.b = [L.bias.detach().double().clone() for L in m.layers]
        self.Sh, self.Sg = Sh, Sg
        self.metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
        self.G = [B.T @ B for (_, _), (B, _) in self.metric]
        self.a_T = aT_sgd(eta, MU, lam, steps)
        self.finite = all(bool(torch.isfinite(p).all()) for p in m.parameters()) and \
            all(bool(torch.isfinite(s).all()) for s in Sh + Sg)
        self._svd = {}
        if cache is not None:
            torch.save(dict(task=task, lam=lam, seed=seed, state=m.state_dict(), W0=W0, Sh=Sh, Sg=Sg,
                            a_T=self.a_T), cache)

    def bases_and_targets(self, arm):
        """(bases, X): the stored net is bases_l + U_l V_l with U_l V_l a refit truncation of X_l."""
        if arm == 'W-q':
            return [torch.zeros_like(w) for w in self.W], self.W
        if arm == 'seed-q':
            return self.W0, [w - w0 for w, w0 in zip(self.W, self.W0)]
        if arm == 'seedA-q':
            bases = [self.a_T * w0 for w0 in self.W0]
            return bases, [w - b for w, b in zip(self.W, bases)]
        raise ValueError(arm)

    def svd(self, arm):
        if arm not in self._svd:
            bases, X = self.bases_and_targets(arm)
            out = []
            for l in range(len(self.shapes)):
                (A, Ai), (B, Bi) = self.metric[l]
                P, S, Qh = E.whitened_svd(X[l], A=A, B=B)
                out.append((P, S, Qh, Bi, Ai))
            self._svd[arm] = (bases, X, out)
        return self._svd[arm]

    def evaluate(self, Ws, test):
        return E.set_and_eval(self.shell, Ws, self.b, self.D, C, test)


def run_arm(net, arm, b, beta, acct, test):
    """One compression configuration on one net: greedy ranks at b-bit costs, refit factors, evaluation.
    Returns a dict of the row fields (val, test, ranks, bytes, ...)."""
    bases, X, svd = net.svd(arm)
    budget, seed_b, bias_b, meta_b, avail = arm_avail(net.shapes, beta, arm, acct)
    costs = [Q.component_bytes(m, n, b) for m, n in net.shapes]
    caps = [min(m, n) for m, n in net.shapes]
    spectra = [s[1] for s in svd]
    ranks, used = E.greedy(spectra, costs, caps, avail)
    fb = factor_bytes(net.shapes, ranks, b)
    if fb != used:
        raise RuntimeError(f'factor byte mismatch {fb} vs {used}')
    Ws, pred, e0 = [], 0.0, 0.0
    for l, r in enumerate(ranks):
        (A, Ai), (B, Bi) = net.metric[l]
        U, V = Q.layer_factors(svd[l], r, b, True, G=net.G[l], dW=X[l])
        Ws.append(bases[l] + U @ V)
        pred += Q.werr(B, A, X[l] - U @ V)
        e0 += Q.werr(B, A, X[l])
    va, te = net.evaluate(Ws, test)
    nbytes = seed_b + fb + bias_b + meta_b
    if nbytes != arm_bytes(net.shapes, ranks, b, arm, acct):
        raise RuntimeError('arm_bytes mismatch')
    return dict(arm=arm, b=b, beta=beta, beta_name=bname(beta), acct=acct, budget=budget, avail=avail,
                seed_bytes=seed_b, bias_bytes_counted=bias_b, meta_bytes_counted=meta_b,
                bias_bytes=E.bias_bytes(net.shapes), factor_bytes=fb, bytes=nbytes, leftover=budget - nbytes,
                budget_ok=nbytes <= budget, ranks=list(ranks),
                bytes_all=arm_bytes(net.shapes, ranks, b, arm, 'all'),
                bytes_weights=arm_bytes(net.shapes, ranks, b, arm, 'weights'),
                values=int(sum(r * (m + n) for r, (m, n) in zip(ranks, net.shapes))),
                pred_E=float(pred), E0=float(e0), val=va, test=te)


# ----------------------------------------------------------------------------- small rivals

def train_small(D, w, lr, lam, seed, eval_steps, test_steps=(), kinds=('small', 'small-q8')):
    """E7b's small-dense training (C.MLP(..., seed=s), stream Batches(n, 64, s), SGD momentum 0.9, batch 64) with
    coupled L2 decay lam (torch SGD weight_decay, all parameters). At each step in eval_steps: val of the fp32 net
    ('small') and of its per-row int8 copy ('small-q8', E7b's e7b_lib.quantise_rows); test at test_steps.
    Returns ({step: {kind: {'val', 'test'?}}}, finite)."""
    m = C.MLP(D['d_in'], [w] * DEPTH, D['n_out'], seed=seed)
    shell = copy.deepcopy(m)
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=MU, weight_decay=lam)
    out = {}
    last = max(eval_steps)

    def ev(step, mm):
        r = {}
        for kind in kinds:
            if kind == 'small':
                target = mm
            else:
                with torch.no_grad():
                    for Ls, Lm in zip(shell.layers, mm.layers):
                        Ls.weight.copy_(E.quantise_rows(Lm.weight.detach(), 8))
                        Ls.bias.copy_(Lm.bias.detach())
                target = shell
            rr = {'val': C.evaluate(target, D['Xva'], D['yva'], D['n_out'])[0]}
            if step in test_steps:
                rr['test'] = C.evaluate(target, D['Xte'], D['yte'], D['n_out'])[0]
            r[kind] = rr
        mm.train()
        out[step] = r

    def hook(s, mm):
        if (s + 1) in eval_steps:
            ev(s + 1, mm)

    C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), last, lr, opt=opt, hook=hook)
    finite = all(bool(torch.isfinite(p).all()) for p in m.parameters())
    return out, finite


# ----------------------------------------------------------------------------- selection

def n_val(task):
    return len(C.TASKS[task](0)['yva'])


def count_of(val, nv):
    c = val * nv
    k = int(round(c))
    if abs(c - k) > 1e-3:
        raise RuntimeError(f'val {val} is not a count over {nv}')
    return k


def rank_configs(cands):
    """cands: list of dicts with 'count' (total correct val answers over tuning seeds), 'lam', 'bytes' (mean
    bytes over tuning seeds in the accounting used), 'order' (position in the SPEC's written order).
    Highest count first; ties (equal count) -> smaller lam, then fewer bytes, then earlier order."""
    return sorted(cands, key=lambda c: (-c['count'], c['lam'], c['bytes'], c['order']))


def comp_order(arm, b):
    return ARMS.index(arm) * len(BITS9) + BITS9.index(b)


def small_order(kind, lr, steps):
    return (KINDS.index(kind) * len(SM_LRS) + SM_LRS.index(lr)) * len(SM_STEPS) + SM_STEPS.index(steps)


def comp_identical(a, b):
    """seedA-q at lambda 0 has a_T = 1 exactly, so it is the same pipeline as seed-q at lambda 0."""
    ka = ('seed-q' if a['arm'] == 'seedA-q' and a['lam'] == 0 else a['arm'], a['lam'], a['b'])
    kb = ('seed-q' if b['arm'] == 'seedA-q' and b['lam'] == 0 else b['arm'], b['lam'], b['b'])
    return ka == kb


def pick_with_runner(cands, same=None):
    """(pick, runner-up, gap in points, near_tie). Runner-up = the next ranked candidate that is not the same
    pipeline as the pick."""
    ranked = rank_configs(cands)
    p = ranked[0]
    ru = None
    for c in ranked[1:]:
        if same is not None and same(p, c):
            continue
        ru = c
        break
    gap = None if ru is None else 100.0 * (p['mean_val'] - ru['mean_val'])
    near = ru is not None and gap <= NEAR_TIE_PTS + 1e-9
    return p, ru, gap, near


def mark(ci):
    """SPEC marks. HURTS implies FAILS (CI upper < 0 < 0.5); shown as 'FAILS, HURTS'."""
    m, lo, hi = ci['mean'], ci['lo'], ci['hi']
    if m <= -0.5 and hi < 0:
        return 'FAILS, HURTS'
    if m >= 0.5 and lo > 0:
        return 'WORKS'
    if hi < 0.5:
        return 'FAILS'
    return 'UNCLEAR'
