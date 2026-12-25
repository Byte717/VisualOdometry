"""E7b (SPEC_E7.md): post-hoc arms 1-13 at equal stored bytes, and recovery tuning (+ft, arm 16).

Usage
  e7b_posthoc.py tune    tuning seeds 100-102: base nets, every post-hoc arm (val only), +ft grid
                         (arms 1, 2, 6, 7, 8, 9 x lr {0.001, 0.003, 0.01}, val at R = 250 and 1000)
                         -> results/e7b_posthoc_tune.jsonl
  e7b_posthoc.py final   final seeds 0-9: base nets (checked against results/e6c_kfac.jsonl), every
                         post-hoc arm (val + test), the E6d reproduction check, and +ft with the (arm, lr)
                         picked on val from the tune file at each beta and R -> results/e7b_posthoc_final.jsonl
  e7b_posthoc.py smoke   one task / seed, nothing recorded (timing and sanity only)

Base nets: e6c_kfac.train_record with E6a's recipes (5 x 64 MLP), K-FAC moments over the last 30% of steps.
"""
import copy
import itertools
import math
import time

import numpy as np
import torch

import common as C
import e7b_lib as E
from e6c_kfac import picked_recipes, sqrt_pair, train_record

TUNE, FINAL = [100, 101, 102], list(range(10))
TASKS = ['digits10', 'planted', 'global']
LOWRANK = {  # arm -> (matrix, metric, allocator, precision)
    'kfac-W': ('W', 'kfac', 'greedy', 'fp32'),
    'kfac-W-lg': ('W', 'kfac', 'lg', 'fp32'),
    'seed+svd-dW': ('dW', 'svd', 'greedy', 'fp32'),
    'seed+act-dW': ('dW', 'act', 'greedy', 'fp32'),
    'seed+grad-dW': ('dW', 'grad', 'greedy', 'fp32'),
    'seed+kfac-dW': ('dW', 'kfac', 'greedy', 'fp32'),
    'seed+kfac-dW-lg': ('dW', 'kfac', 'lg', 'fp32'),
    'seed+kfac-dW-q8': ('dW', 'kfac', 'greedy', 'int8'),
    'seed+kfac-dW-q4': ('dW', 'kfac', 'greedy', 'int4'),
}
OTHER = ['seed+sign-dW', 'seed+sign+kfac-dW', 'seed+sparse-dW', 'seed+obs-dW']
FT_ARMS = ['kfac-W', 'kfac-W-lg', 'seed+kfac-dW', 'seed+kfac-dW-lg', 'seed+kfac-dW-q8', 'seed+kfac-dW-q4']
FT_LRS = [0.001, 0.003, 0.01]
FT_RS = [250, 1000]
BITS = {'fp32': None, 'int8': 8, 'int4': 4}
CODE = None


class NullRec:
    code = 'smoke'

    def write(self, **row):
        pass


def bname(beta):
    return E.BETA_NAMES[beta]


class Net:
    """A trained base net with everything the post-hoc arms need."""

    def __init__(self, task, seed):
        self.task, self.seed = task, seed
        self.D = D = C.TASKS[task](seed)
        lr, steps, _ = picked_recipes()[task]
        self.lr, self.steps = lr, steps
        t0 = time.time()
        m, W0, Sh, Sg = train_record(D, [64] * 5, lr, steps, seed)
        self.train_s = time.time() - t0
        self.m = m
        self.shell = copy.deepcopy(m)
        self.shapes = [tuple(L.weight.shape) for L in m.layers]
        self.W = [L.weight.detach().double().clone() for L in m.layers]
        self.W0 = [w.double().clone() for w in W0]
        self.dW = [w - w0 for w, w0 in zip(self.W, self.W0)]
        self.b = [L.bias.detach().double().clone() for L in m.layers]
        self.Sh, self.Sg = Sh, Sg
        self.metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
        self.Xc, self.yc = D['Xtr'][:1024], D['ytr'][:1024]
        self._svd = {}

    def svd(self, X, metric):
        key = (X, metric)
        if key not in self._svd:
            out = []
            for l in range(len(self.shapes)):
                M = (self.W if X == 'W' else self.dW)[l]
                (A, Ai), (B, Bi) = self.metric[l]
                useA = metric in ('act', 'kfac')
                useB = metric in ('grad', 'kfac')
                P, S, Qh = E.whitened_svd(M, A=A if useA else None, B=B if useB else None)
                out.append((P, S, Qh, Bi if useB else None, Ai if useA else None))
            self._svd[key] = out
        return self._svd[key]

    def svd_of(self, M_list, metric):
        out = []
        for l, M in enumerate(M_list):
            (A, Ai), (B, Bi) = self.metric[l]
            useA = metric in ('act', 'kfac')
            useB = metric in ('grad', 'kfac')
            P, S, Qh = E.whitened_svd(M, A=A if useA else None, B=B if useB else None)
            out.append((P, S, Qh, Bi if useB else None, Ai if useA else None))
        return out

    def evaluate(self, Ws, bs=None, test=False):
        return E.set_and_eval(self.shell, Ws, self.b if bs is None else bs, self.D, C, test)

    def calib(self, Ws):
        return E.calib_loss(Ws, self.b, self.Xc, self.yc, self.D['n_out'], C)


def factors_at(svd, ranks, bits):
    Us, Vs = [], []
    for (P, S, Qh, Bi, Ai), r in zip(svd, ranks):
        U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi, Ai=Ai)
        if bits is not None and r > 0:
            U, V = E.quantise_factors(U, V, bits)
        Us.append(U)
        Vs.append(V)
    return Us, Vs


def lowrank_arm(net, arm, beta):
    X, metric, alloc, prec = LOWRANK[arm]
    budget = E.budget_bytes(net.shapes, beta)
    seed_b = E.SEED_BYTES if X == 'dW' else 0
    avail = budget - seed_b
    costs = [E.lowrank_component_bytes(m, n, prec) for m, n in net.shapes]
    caps = [min(m, n) for m, n in net.shapes]
    svd = net.svd(X, metric)
    bases = net.W0 if X == 'dW' else [torch.zeros_like(w) for w in net.W]
    bits = BITS[prec]
    extra = {}
    if alloc == 'greedy':
        ranks, used = E.greedy([s[1] for s in svd], costs, caps, avail)
    else:
        cache = {}

        def layer_w(l, r):
            if (l, r) not in cache:
                P, S, Qh, Bi, Ai = svd[l]
                U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi, Ai=Ai)
                cache[(l, r)] = bases[l] + U @ V
            return cache[(l, r)]

        def loss_of(rr):
            return net.calib([layer_w(l, r) for l, r in enumerate(rr)])

        ranks, used, n_eval, trace = E.loss_greedy(loss_of, costs, caps, avail)
        extra = {'n_loss_evals': n_eval, 'calib_loss_final': trace[-1][1] if trace else None}
    Us, Vs = factors_at(svd, ranks, bits)
    Ws = [b + U @ V for b, U, V in zip(bases, Us, Vs)]
    nbytes = seed_b + used
    info = dict(arm=arm, beta=beta, beta_name=bname(beta), budget=budget, bytes=nbytes, seed_bytes=seed_b,
                leftover=budget - nbytes, over=max(0, nbytes - budget), ranks=ranks, costs=costs, precision=prec,
                values=sum(r * (m + n) for r, (m, n) in zip(ranks, net.shapes)), **extra)
    return Ws, info, (bases, Us, Vs, bits)


def sign_parts(net):
    scales = [float(d.abs().mean()) for d in net.dW]
    Sd = [s * torch.sign(d) for s, d in zip(scales, net.dW)]
    nbytes = E.SEED_BYTES + sum(E.sign_layer_bytes(m, n) for m, n in net.shapes)
    return scales, Sd, nbytes


def other_arm(net, arm, beta):
    budget = E.budget_bytes(net.shapes, beta)
    if arm == 'seed+sign-dW':
        scales, Sd, nbytes = sign_parts(net)
        Ws = [w0 + s for w0, s in zip(net.W0, Sd)]
        return Ws, dict(arm=arm, beta=beta, beta_name=bname(beta), budget=budget, bytes=nbytes,
                        seed_bytes=E.SEED_BYTES, leftover=budget - nbytes, over=max(0, nbytes - budget),
                        sign_scales=scales, values=sum(m * n for m, n in net.shapes))
    if arm == 'seed+sign+kfac-dW':
        scales, Sd, sbytes = sign_parts(net)
        resid = [d - s for d, s in zip(net.dW, Sd)]
        svd = net.svd_of(resid, 'kfac')
        costs = [E.lowrank_component_bytes(m, n, 'fp32') for m, n in net.shapes]
        caps = [min(m, n) for m, n in net.shapes]
        ranks, used = E.greedy([s[1] for s in svd], costs, caps, budget - sbytes)
        Us, Vs = factors_at(svd, ranks, None)
        Ws = [w0 + s + U @ V for w0, s, U, V in zip(net.W0, Sd, Us, Vs)]
        nbytes = sbytes + used
        return Ws, dict(arm=arm, beta=beta, beta_name=bname(beta), budget=budget, bytes=nbytes,
                        seed_bytes=E.SEED_BYTES, leftover=budget - nbytes, over=max(0, nbytes - budget),
                        sign_scales=scales, ranks=ranks, costs=costs, sign_bytes=sbytes)
    # sparse arms
    if arm == 'seed+sparse-dW':
        scores = [d.abs() for d in net.dW]
    else:  # seed+obs-dW: (dW_ij)^2 (S_g)_ii (S_h)_jj
        scores = [d.pow(2) * torch.diagonal(sg)[:, None] * torch.diagonal(sh)[None, :]
                  for d, sh, sg in zip(net.dW, net.Sh, net.Sg)]
    masks, ks, used, thr = E.sparse_select(scores, net.shapes, budget - E.SEED_BYTES)
    Ws = [w0 + torch.where(mk, d, torch.zeros_like(d)) for w0, d, mk in zip(net.W0, net.dW, masks)]
    nbytes = E.SEED_BYTES + used
    return Ws, dict(arm=arm, beta=beta, beta_name=bname(beta), budget=budget, bytes=nbytes,
                    seed_bytes=E.SEED_BYTES, leftover=budget - nbytes, over=max(0, nbytes - budget),
                    ks=ks, threshold=thr, values=sum(ks),
                    index_bytes=[E.sparse_layer_bytes(m, n, k) - 4 * k for (m, n), k in zip(net.shapes, ks)])


def budget_ok(info):
    """Every row must fit; the only allowed overshoot is the sign arm at beta = 1/32 (its natural size)."""
    if info['bytes'] <= info['budget']:
        return True
    return info['arm'] == 'seed+sign-dW' and info['beta'] == 1 / 32


def run_ft(net, parts, lr, steps, eval_at, test_at=()):
    """Recovery tuning of the stored factors and the biases. Returns {step: (val, test)} and a flag."""
    bases, Us, Vs, bits = parts
    model = E.FactorNet(bases, Us, Vs, net.b, bits=bits)
    out = {}

    def ev(step):
        Ws, bs = model.eval_weights()
        va, te = net.evaluate(Ws, bs, test=step in test_at)
        out[step] = (va, te)

    if 0 in eval_at:
        ev(0)
    batches = C.Batches(len(net.D['Xtr']), 64, 2000 + net.seed)

    def hook(s, mm):
        if (s + 1) in eval_at and (s + 1) != steps:
            ev(s + 1)

    if steps > 0:
        C.sgd_steps(model, net.D['Xtr'], net.D['ytr'], net.D['n_out'], batches, steps, lr, hook=hook)
        ev(steps)
    finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    return out, finite


def posthoc_rows(net, rec, phase, test):
    """Every post-hoc arm at every beta; returns {(arm, beta): (val, parts)} for the +ft arms."""
    keep = {}
    nerr = 0
    for beta in E.BETAS:
        for arm in list(LOWRANK) + OTHER:
            if arm == 'seed+sign+kfac-dW' and beta < 0.05:
                continue
            t0 = time.time()
            try:
                if arm in LOWRANK:
                    Ws, info, parts = lowrank_arm(net, arm, beta)
                else:
                    Ws, info = other_arm(net, arm, beta)
                    parts = None
                va, te = net.evaluate(Ws, test=test)
                ok = budget_ok(info)
                row = dict(kind='posthoc', phase=phase, task=net.task, seed=net.seed, val=va, test=te,
                           bias_bytes=E.bias_bytes(net.shapes), budget_ok=ok, secs=round(time.time() - t0, 3), **info)
                if not ok:
                    row['error'] = 'over budget'
                    nerr += 1
                rec.write(**row)
                if arm in FT_ARMS:
                    keep[(arm, beta)] = (va, parts)
            except Exception as ex:  # recorded, not dropped
                nerr += 1
                rec.write(kind='posthoc', phase=phase, task=net.task, seed=net.seed, arm=arm, beta=beta,
                          beta_name=bname(beta), error=repr(ex))
    return keep, nerr


def full_row(net, rec, phase, test, e6c=None):
    va, te = C.evaluate(net.m, net.D['Xva'], net.D['yva'], net.D['n_out'])[0], None
    row = dict(kind='full', phase=phase, task=net.task, seed=net.seed, lr=net.lr, steps=net.steps, val=va,
               train_s=round(net.train_s, 2), shapes=net.shapes, dense_bytes=4 * E.dense_weight_values(net.shapes),
               bias_bytes=E.bias_bytes(net.shapes))
    if test:
        te = C.evaluate(net.m, net.D['Xte'], net.D['yte'], net.D['n_out'])[0]
        row['test'] = te
        ref = e6c.get((net.task, net.seed)) if e6c is not None else None
        row['e6c_test'] = ref
        row['check_e6c'] = (ref == te)
        if ref != te:
            row['error'] = 'base net does not reproduce e6c_kfac full test accuracy'
    rec.write(**row)
    return row


def e6d_check(net, rec, e6d):
    """My greedy (value costs, E6d's budget) must give E6d's kfac-greedy ranks; record accuracy match too."""
    svd = net.svd('dW', 'kfac')
    costs = [m + n for m, n in net.shapes]
    caps = [min(m, n) for m, n in net.shapes]
    for rho in (0.05, 0.1):
        ref = e6d.get((net.task, net.seed, rho))
        if ref is None:
            continue
        ranks, used = E.greedy([s[1] for s in svd], costs, caps, ref['budget'])
        Us, Vs = factors_at(svd, ranks, None)
        va, te = net.evaluate([w0 + U @ V for w0, U, V in zip(net.W0, Us, Vs)], test=True)
        rec.write(kind='check_e6d', task=net.task, seed=net.seed, rho=rho, ranks=ranks, e6d_ranks=ref['ranks'],
                  ranks_match=(ranks == ref['ranks']), test=te, e6d_test=ref['test'],
                  test_match=(te == ref['test']), val=va, e6d_val=ref['val'])


def tune(rec):
    for task in TASKS:
        for s in TUNE:
            t0 = time.time()
            net = Net(task, s)
            full_row(net, rec, 'tune', test=False)
            keep, nerr = posthoc_rows(net, rec, 'tune', test=False)
            nft = 0
            for beta in E.BETAS:
                for arm in FT_ARMS:
                    va0, parts = keep[(arm, beta)]
                    for lr in FT_LRS:
                        t1 = time.time()
                        out, finite = run_ft(net, parts, lr, max(FT_RS), eval_at={0, *FT_RS})
                        row = dict(kind='ft_tune', phase='tune', task=task, seed=s, beta=beta, beta_name=bname(beta),
                                   arm=arm, lr=lr, posthoc_val=va0, val0=out[0][0], step0_match=(out[0][0] == va0),
                                   val_by_R={str(R): out[R][0] for R in FT_RS}, finite=finite,
                                   secs=round(time.time() - t1, 2))
                        if not finite:
                            row['error'] = 'diverged (non-finite parameters)'
                        if out[0][0] != va0:
                            row['error'] = row.get('error', '') + ' step-0 accuracy differs from post-hoc'
                        rec.write(**row)
                        nft += 1
            print(task, s, 'tune done', nft, 'ft runs', nerr, 'errors', round(time.time() - t0, 1), 's', flush=True)


def ft_picks():
    rows = [r for r in C.read_jsonl('e7b_posthoc_tune') if r.get('kind') == 'ft_tune']
    picks = {}
    for task in TASKS:
        for beta in E.BETAS:
            for R in FT_RS:
                best = None
                for arm in FT_ARMS:  # fixed order: ties go to the earlier (arm, lr)
                    for lr in FT_LRS:
                        vals = [r['val_by_R'][str(R)] for r in rows
                                if r['task'] == task and r['beta'] == beta and r['arm'] == arm and r['lr'] == lr]
                        if len(vals) != len(TUNE):
                            raise RuntimeError(f'missing tune rows {task} {beta} {arm} {lr}: {len(vals)}')
                        v = float(np.mean(vals))
                        if best is None or v > best[0]:
                            best = (v, arm, lr)
                # the arm a post-hoc-only pick would have chosen (for the record)
                ph = {}
                for arm in FT_ARMS:
                    ph[arm] = float(np.mean([r['posthoc_val'] for r in rows if r['task'] == task and r['beta'] == beta
                                             and r['arm'] == arm and r['lr'] == FT_LRS[0]]))
                picks[(task, beta, R)] = dict(arm=best[1], lr=best[2], val=best[0],
                                              posthoc_best_arm=max(FT_ARMS, key=lambda a: ph[a]), posthoc_vals=ph)
    return picks


def final(rec):
    e6c = {(r['task'], r['seed']): r['test'] for r in C.read_jsonl('e6c_kfac') if r['kind'] == 'full'}
    e6d = {(r['task'], r['seed'], r['rho']): r for r in C.read_jsonl('e6d_alloc') if r['arm'] == 'kfac-greedy'}
    picks = ft_picks()
    for (task, beta, R), p in picks.items():
        rec.write(kind='ft_pick', task=task, beta=beta, beta_name=bname(beta), R=R, **p)
    for task in TASKS:
        for s in FINAL:
            t0 = time.time()
            net = Net(task, s)
            fr = full_row(net, rec, 'final', test=True, e6c=e6c)
            e6d_check(net, rec, e6d)
            keep, nerr = posthoc_rows(net, rec, 'final', test=True)
            for beta in E.BETAS:
                for R in FT_RS:
                    p = picks[(task, beta, R)]
                    va0, parts = keep[(p['arm'], beta)]
                    t1 = time.time()
                    out, finite = run_ft(net, parts, p['lr'], R, eval_at={0, R}, test_at={R})
                    row = dict(kind='ft_final', phase='final', task=task, seed=s, beta=beta, beta_name=bname(beta),
                               R=R, arm=p['arm'], lr=p['lr'], posthoc_val=va0, val0=out[0][0],
                               step0_match=(out[0][0] == va0), val=out[R][0], test=out[R][1], finite=finite,
                               base_steps=net.steps, secs=round(time.time() - t1, 2))
                    if not finite:
                        row['error'] = 'diverged (non-finite parameters)'
                    if out[0][0] != va0:
                        row['error'] = row.get('error', '') + ' step-0 accuracy differs from post-hoc'
                    rec.write(**row)
            print(task, s, 'final done; full test', round(fr['test'], 4), 'e6c match', fr['check_e6c'], nerr,
                  'errors', round(time.time() - t0, 1), 's', flush=True)


def smoke():
    rec = NullRec()
    t0 = time.time()
    net = Net('digits10', 100)
    print('train', round(time.time() - t0, 2), 's', flush=True)
    t0 = time.time()
    keep, nerr = posthoc_rows(net, rec, 'smoke', test=False)
    print('posthoc all', round(time.time() - t0, 2), 's', nerr, 'errors', flush=True)
    for beta in E.BETAS:
        for arm in list(LOWRANK) + OTHER:
            if arm == 'seed+sign+kfac-dW' and beta < 0.05:
                continue
            Ws, info, *_ = (lowrank_arm(net, arm, beta) if arm in LOWRANK else other_arm(net, arm, beta) + (None,))
            va, _ = net.evaluate(Ws)
            print(bname(beta), arm, 'val', round(va, 4), 'bytes', info['bytes'], 'budget', info['budget'],
                  'ranks', info.get('ranks', info.get('ks')), flush=True)
    va0, parts = keep[('seed+kfac-dW-q8', 0.05)]
    t0 = time.time()
    out, finite = run_ft(net, parts, 0.003, 1000, eval_at={0, 250, 1000})
    print('ft q8 0.05', {k: round(v[0], 4) for k, v in out.items()}, 'posthoc', round(va0, 4), finite,
          round(time.time() - t0, 2), 's', flush=True)
    va0, parts = keep[('kfac-W', 0.05)]
    out, finite = run_ft(net, parts, 0.01, 1000, eval_at={0, 250, 1000})
    print('ft kfac-W 0.05', {k: round(v[0], 4) for k, v in out.items()}, 'posthoc', round(va0, 4), finite, flush=True)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part = argv[1]
    if part == 'smoke':
        smoke()
        return 0
    rec = C.Recorder('e7b_posthoc_' + part, [__file__, C.__file__, E.__file__,
                                             __file__.replace('e7b_posthoc.py', 'e6c_kfac.py')])
    print('code', rec.code, flush=True)
    {'tune': tune, 'final': final}[part](rec)
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
