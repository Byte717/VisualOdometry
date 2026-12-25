"""E8a (SPEC_E8.md): the seed's share of the trained weights under weight decay (SGD) and under AdamW.

Theory (SPEC E8a). SGD with momentum mu, coupled L2 decay lambda, lr eta: the coefficient a_t of W_0 in W_t
follows the data-free scalar recurrence
    b_t = mu b_{t-1} + lambda a_t  (b_{-1} = 0),   a_{t+1} = a_t - eta b_t,   a_0 = 1,
which matches torch.optim.SGD (its momentum buffer starts as the first d_t). AdamW: a_T = (1 - eta lambda)^T.
torch multiplies a float32 parameter by the scalar (1 - eta lambda) after rounding that scalar to float32, so
the factor the float32 optimiser actually applies is fl32(1 - eta lambda)^T; both values are recorded and the
arms use the float32 one (built-in check 1 shows the difference; RESULT_E8a.md, deviation list).

Arms (post-hoc, per net; greedy allocation, E6d's rule, fp32 factors, biases full):
  kfac-W  : B^-1 [B W A]_r A^-1                       (E7a's own code path, e7a_sweep._measure)
  seed    : W_0 + B^-1 [B (W - W_0) A]_r A^-1          (E7a's `seed+kfac-dW`, same code path)
  seedA   : a_T W_0 + B^-1 [B (W - a_T W_0) A]_r A^-1   (a_T from the recipe)
  seedC   : c_l W_0 + B^-1 [B (W - c_l W_0) A]_r A^-1,  c_l = <B W A, B W_0 A> / |B W_0 A|^2 (fp32)
Values protocol at rho in {0.05, 0.1, 0.2} (budget = stored values of the uniform rank-fraction arm, as E7a);
bytes protocol: each arm with int8 factors at beta = 0.05 (E7b's accounting and greedy, e7b_lib).

Usage (from code/):
  e8a_run.py selftest              recurrence vs the SPEC's worked examples; train_record_opt(SGD) == E7a's
                                   train_record_wd bit for bit (one net per task)  -> results/e8a_selftest.jsonl
  e8a_run.py check1                built-in check 1, pure decay (zero gradients), SGD and AdamW, float32 and
                                   float64                                          -> results/e8a_check1.jsonl
  e8a_run.py grid                  print and record the decay grids                -> results/e8a_grid.jsonl
  e8a_run.py sgd <part> <tasks> <decay ids|all> <seeds: final|tune|all|list>      -> results/e8a_sgd_<part>.jsonl
  e8a_run.py adamtune <tasks>      AdamW lr in {3e-4, 1e-3, 3e-3} at lambda 0, tuning seeds (val only)
                                                                                    -> results/e8a_adamtune.jsonl
  e8a_run.py adam <part> <tasks> <decay ids|all> <seeds>  AdamW grid at the picked lr -> results/e8a_adam_<part>.jsonl
Nets whose 'net' row already exists in the output file are skipped (resume).
Tuning-seed rows carry val only: their test fields are removed before writing (test never stored).
"""
import json
import math
import os
import time
import traceback

import numpy as np
import torch

import common as C
import e7b_lib as E
from e6c_kfac import picked_recipes, sqrt_pair
from e6d_alloc import greedy
from e7a_sweep import _measure, energy_rank, eval_with, finite, tr, train_record_wd

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['digits10', 'planted', 'global']
FINAL = list(range(10))
TUNE = [100, 101, 102]
MU = 0.9
RHOS = [0.05, 0.1, 0.2]
E7A_WDS = [0.0, 1e-3, 1e-2, 3e-2]
SGD_TARGETS = [0.9, 0.7, 0.5, 0.1, 0.03]
ADAM_LRS = [3e-4, 1e-3, 3e-3]
ADAM_TARGETS = [1.0, 0.7, 0.3, 0.03]
BETA_BYTES = 0.05
ARMS = ['kfac-W', 'seed', 'seedA', 'seedC']
CODE_PATHS = [os.path.join(HERE, f) for f in ('e8a_run.py', 'common.py', 'e6c_kfac.py', 'e6d_alloc.py',
                                               'e7a_sweep.py', 'e7b_lib.py')]


# ----------------------------------------------------------------------------- the scalar a_T

def aT_sgd(eta, mu, lam, T):
    """Coefficient of W_0 in W_T for torch SGD(momentum mu, coupled decay lam), exact recurrence (float64)."""
    a, b = 1.0, 0.0
    for _ in range(T):
        b = mu * b + lam * a
        a = a - eta * b
    return a


def aT_adamw(eta, lam, T):
    """(1 - eta lam)^T in float64 (the SPEC's formula)."""
    return (1.0 - eta * lam) ** T


def aT_adamw_f32(eta, lam, T):
    """fl32(1 - eta lam)^T: the factor torch's float32 AdamW applies (its scalar is rounded to float32)."""
    return float(np.float32(1.0 - eta * lam)) ** T


def sig3(x):
    return float(f'{x:.3g}')


def bisect_sgd(eta, mu, T, target, lo=1e-9, hi=1e-2, it=200):
    """lambda with aT_sgd = target; bisection on log lambda. On [lo, hi] the recurrence's 2 x 2 map has real
    eigenvalues for eta <= 0.1 (eta lambda < (1 - sqrt(mu))^2 = 0.0026), so a_T decreases monotonically."""
    assert eta * hi < (1 - math.sqrt(mu)) ** 2, (eta, hi)
    assert aT_sgd(eta, mu, lo, T) > target > aT_sgd(eta, mu, hi, T), (eta, T, target)
    for _ in range(it):
        mid = math.sqrt(lo * hi)
        if aT_sgd(eta, mu, mid, T) > target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def sgd_grid(task):
    """[(decay id, lambda, a_T, target or None)] for one task's recipe."""
    eta, T, _ = picked_recipes()[task]
    out = []
    for wd in E7A_WDS:
        out.append((f'wd{wd:g}', wd, aT_sgd(eta, MU, wd, T), None))
    for tg in SGD_TARGETS:
        lam = sig3(bisect_sgd(eta, MU, T, tg))
        out.append((f'aT{tg:g}', lam, aT_sgd(eta, MU, lam, T), tg))
    return out


def adam_grid(task, eta):
    _, T, _ = picked_recipes()[task]
    out = []
    for tg in ADAM_TARGETS:
        lam = 0.0 if tg == 1.0 else sig3((1.0 - tg ** (1.0 / T)) / eta)
        out.append((f'aT{tg:g}', lam, aT_adamw_f32(eta, lam, T), tg))
    return out


# ----------------------------------------------------------------------------- training

def train_record_opt(D, widths, steps, seed, make_opt, rec_frac=0.3):
    """E7a's train_record_wd with the optimiser built by make_opt(params) (same init, stream, hooks)."""
    m = C.MLP(D['d_in'], widths, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    nL = len(m.layers)
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    cnt = [0] * nL
    on = {'v': False}
    hs = []
    for i, L in enumerate(m.layers):
        def fwd(mod, inp, out, i=i):
            if on['v']:
                h = inp[0].detach().double()
                Sh[i] += h.T @ h

        def bwd(mod, gin, gout, i=i):
            if on['v']:
                d = gout[0].detach().double()
                d = d.reshape(d.shape[0], -1) * d.shape[0]  # per-example gradient of the mean loss
                Sg[i] += d.T @ d
                cnt[i] += d.shape[0]
        hs.append(L.register_forward_hook(fwd))
        hs.append(L.register_full_backward_hook(bwd))
    start = int((1 - rec_frac) * steps)

    def hook(s, mm):
        on['v'] = (s + 1) >= start

    opt = make_opt(m.parameters())
    C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, seed), steps, None, opt=opt,
                hook=hook)
    for h in hs:
        h.remove()
    Sh = [s / c for s, c in zip(Sh, cnt)]
    Sg = [s / c for s, c in zip(Sg, cnt)]
    return m, W0, Sh, Sg


def adamw_maker(lr, lam):
    return lambda params: torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=lam)


def sgd_maker(lr, lam):
    """Exactly E7a's optimiser (train_record_wd): SGD(momentum 0.9, coupled decay on all parameters)."""
    return lambda params: torch.optim.SGD(params, lr=lr, momentum=MU, weight_decay=lam)


# ----------------------------------------------------------------------------- measurement

def rel_erank(S, m, n):
    return energy_rank(S) / min(m, n)


def int8_arm(Ws, bases, metric, shapes, seed_b):
    """E7b's int8 protocol: whitened SVD of Ws - bases, greedy with int8 byte costs, balanced factors
    quantised per vector. Returns (weights, info)."""
    budget = E.budget_bytes(shapes, BETA_BYTES)
    avail = budget - seed_b
    costs = [E.lowrank_component_bytes(m, n, 'int8') for m, n in shapes]
    caps = [min(m, n) for m, n in shapes]
    svds = []
    for l, (W, b) in enumerate(zip(Ws, bases)):
        (A, Ai), (B, Bi) = metric[l]
        P, S, Qh = E.whitened_svd(W - b, A=A, B=B)
        svds.append((P, S, Qh, Bi, Ai))
    ranks, used = E.greedy([s[1] for s in svds], costs, caps, avail)
    out = []
    for (P, S, Qh, Bi, Ai), r, b in zip(svds, ranks, bases):
        U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi, Ai=Ai)
        if r > 0:
            U, V = E.quantise_factors(U, V, 8)
        out.append(b + U @ V)
    nbytes = seed_b + used
    assert nbytes <= budget, (nbytes, budget)
    return out, dict(beta=BETA_BYTES, budget=budget, bytes=nbytes, seed_bytes=seed_b, leftover=budget - nbytes,
                     ranks=list(ranks), costs=costs, precision='int8',
                     values=sum(r * (m + n) for r, (m, n) in zip(ranks, shapes)))


def strip_test(row):
    """Tuning seeds: val only. Remove every test field before the row is written."""
    out = {k: v for k, v in row.items() if not k.startswith('test')}
    out['test_removed'] = True
    return out


def measure(base, s, D, m, W0, Sh, Sg, t0, train_s, a_T, split):
    """Rows for one trained net: E7a's net row and E7a-path greedy rows for kfac-W / seed, plus seedA, seedC,
    the int8 bytes protocol and the per-layer seed-share statistics."""
    cfg = dict(lr=base['lr'], steps=base['steps'], wd=base['lam'], width=64, steps_mult=1.0, sweeps=[])
    rows7 = _measure(base['task'], base['decay_id'], cfg, s, D, m, W0, Sh, Sg, t0, train_s)
    net7 = rows7[0]
    drop = ('task', 'cfg', 'sweeps', 'wd', 'width', 'steps_mult', 'lr', 'steps', 'seed', 'kind')
    net = dict(base, kind='net', **{k: v for k, v in net7.items() if k not in drop})
    if net7['diverged']:
        return [net]
    with torch.no_grad():
        Ws = [L.weight.detach().double() for L in m.layers]
        W0d = [w.double() for w in W0]
        shapes = [tuple(w.shape) for w in Ws]
        costs = [a + b for a, b in shapes]
        caps = [min(a, b) for a, b in shapes]
        metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
        # c_l in the K-FAC metric (same damped A, B as the truncation), stored as fp32
        cs = []
        for l in range(len(Ws)):
            (A, _), (B, _) = metric[l]
            K0 = B @ W0d[l] @ A
            KW = B @ Ws[l] @ A
            den = float((K0 * K0).sum())
            cs.append(float(np.float32(float((KW * K0).sum()) / den)) if den > 0 else 0.0)
        Rs = [w - a_T * w0 for w, w0 in zip(Ws, W0d)]
        Cs = [w - c * w0 for w, c, w0 in zip(Ws, cs, W0d)]
        dWs = [w - w0 for w, w0 in zip(Ws, W0d)]
        kfac_svd = {}
        for name, Ms in (('seedA', Rs), ('seedC', Cs)):
            kfac_svd[name] = [torch.linalg.svd(B @ M @ A, full_matrices=False)
                              for M, ((A, _), (B, _)) in zip(Ms, metric)]
        # per-layer statistics
        for l, lay in enumerate(net['layers']):
            mm, nn_ = shapes[l]
            (A, _), (B, _) = metric[l]
            sv = {k: torch.linalg.svdvals(M) for k, M in (('W', Ws[l]), ('dW', dWs[l]), ('R', Rs[l]))}
            svk = {k: torch.linalg.svdvals(B @ M @ A) for k, M in (('W', Ws[l]), ('dW', dWs[l]), ('R', Rs[l]))}
            nW = float(Ws[l].norm())
            lay.update(a_T=a_T, c=cs[l], norm_R=float(Rs[l].norm()),
                       rel_R=float(Rs[l].norm()) / nW if nW > 0 else None,
                       rerank_W=rel_erank(sv['W'], mm, nn_), rerank_dW=rel_erank(sv['dW'], mm, nn_),
                       rerank_R=rel_erank(sv['R'], mm, nn_), rerank_kW=rel_erank(svk['W'], mm, nn_),
                       rerank_kdW=rel_erank(svk['dW'], mm, nn_), rerank_kR=rel_erank(svk['R'], mm, nn_),
                       erank_R=energy_rank(sv['R']), erank_kR=energy_rank(svk['R']))
        net['c'] = cs
        rows = [net]
        # values protocol: kfac-W and seed from E7a's own rows
        for r7 in rows7[1:]:
            if r7['alloc'] == 'greedy' and r7['rho'] in RHOS and r7['arm'] in ('kfac-W', 'seed+kfac-dW'):
                arm = 'seed' if r7['arm'] == 'seed+kfac-dW' else 'kfac-W'
                rows.append(dict(base, kind='comp', protocol='values', arm=arm, path='e7a_sweep._measure',
                                 rho=r7['rho'], ranks=r7['ranks'], stored=r7['stored'], budget=r7['budget'],
                                 leftover=r7['leftover'], val=r7['val'], test=r7['test']))
        # seedA, seedC: same helpers (tr, greedy, eval_with) as E7a
        for rho in RHOS:
            uni = [max(1, round(rho * c)) for c in caps]
            budget = sum(r * c for r, c in zip(uni, costs))
            for arm, bases_ in (('seedA', [a_T * w0 for w0 in W0d]), ('seedC', [c * w0 for c, w0 in zip(cs, W0d)])):
                svds = kfac_svd[arm]
                ranks = greedy([sv[1] for sv in svds], costs, caps, budget)
                Wn = []
                for i, r in enumerate(ranks):
                    (A, Ai), (B, Bi) = metric[i]
                    Wn.append(bases_[i] + Bi @ tr(svds[i], r) @ Ai)
                cva, cte = eval_with(m, Wn, D)
                stored = int(sum(r * c for r, c in zip(ranks, costs)))
                assert stored <= budget
                rows.append(dict(base, kind='comp', protocol='values', arm=arm, path='e8a', rho=rho,
                                 ranks=list(ranks), stored=stored, budget=int(budget),
                                 leftover=int(budget - stored), val=cva, test=cte))
        # bytes protocol: int8 factors at beta = 0.05
        L = len(Ws)
        plan = [('kfac-W', [torch.zeros_like(w) for w in Ws], 0),
                ('seed', W0d, E.SEED_BYTES),
                ('seedA', [a_T * w0 for w0 in W0d], E.SEED_BYTES),
                ('seedC', [c * w0 for c, w0 in zip(cs, W0d)], E.SEED_BYTES + 4 * L)]
        for arm, bases_, sb in plan:
            Wn, info = int8_arm(Ws, bases_, metric, shapes, sb)
            cva, cte = eval_with(m, Wn, D)
            rows.append(dict(base, kind='comp', protocol='bytes_int8', arm=arm, path='e8a', val=cva, test=cte, **info))
    net['total_s'] = round(time.time() - t0, 2)
    if split == 'tune':
        rows = [strip_test(r) for r in rows]
    return rows


# ----------------------------------------------------------------------------- drivers

def seeds_of(arg):
    if arg == 'final':
        return FINAL
    if arg == 'tune':
        return TUNE
    if arg == 'all':
        return FINAL + TUNE
    return [int(x) for x in arg.split(',')]


def done_set(rec):
    done = set()
    with open(rec.path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get('kind') == 'net':
                    done.add((r['task'], r['opt'], r['decay_id'], r.get('lr'), r['seed']))
    return done


def run_nets(rec, jobs):
    """jobs: list of (base dict, seed, make_opt, a_T). Trains, measures, writes; errors recorded."""
    done = done_set(rec)
    n_err = 0
    data = {}
    for base, s, make_opt, a_T in jobs:
        key = (base['task'], base['opt'], base['decay_id'], base['lr'], s)
        if key in done:
            continue
        split = 'tune' if s in TUNE else 'final'
        b = dict(base, seed=s, split=split)
        dk = (base['task'], s)
        if dk not in data:
            data[dk] = C.TASKS[base['task']](s)
        D = data[dk]
        t0 = time.time()
        try:
            m, W0, Sh, Sg = train_record_opt(D, [64] * 5, base['steps'], s, make_opt)
            train_s = time.time() - t0
            rows = measure(b, s, D, m, W0, Sh, Sg, t0, train_s, a_T, split)
        except Exception as e:  # recorded, not hidden
            n_err += 1
            rec.write(kind='net', **b, error=repr(e), tb=traceback.format_exc())
            print('ERROR', key, repr(e), flush=True)
            continue
        for r in rows:
            rec.write(**r)
        net = rows[0]
        adv = None
        if not net['diverged']:
            g = {(r['arm']): r.get('val' if split == 'tune' else 'test') for r in rows[1:]
                 if r['protocol'] == 'values' and r['rho'] == 0.1}
            adv = {a: round(100 * (g[a] - g['kfac-W']), 2) for a in ('seed', 'seedA', 'seedC')}
        print(key, split, 'dense', round(net.get('val' if split == 'tune' else 'test'), 4), 'aT',
              f'{a_T:.3g}', 'adv0.1', adv, 'div', net['diverged'], 't', net.get('total_s', net['train_s']),
              flush=True)
    print('errors', n_err, flush=True)
    return n_err


def cmd_sgd(part, tasks, ids, seeds):
    rec = C.Recorder('e8a_sgd_' + part, CODE_PATHS)
    print('code', rec.code, flush=True)
    jobs = []
    for task in tasks:
        eta, T, _ = picked_recipes()[task]
        for did, lam, a_T, tg in sgd_grid(task):
            if ids != 'all' and did not in ids:
                continue
            base = dict(task=task, opt='sgd', decay_id=did, lam=lam, lr=eta, steps=T, momentum=MU, a_T=a_T,
                        a_T_target=tg)
            for s in seeds:
                jobs.append((base, s, sgd_maker(eta, lam), a_T))
    return run_nets(rec, jobs)


def cmd_adamtune(tasks):
    rec = C.Recorder('e8a_adamtune', CODE_PATHS)
    print('code', rec.code, flush=True)
    jobs = []
    for task in tasks:
        _, T, _ = picked_recipes()[task]
        for lr in ADAM_LRS:
            base = dict(task=task, opt='adamw', decay_id='aT1', lam=0.0, lr=lr, steps=T, stage='lr_tune',
                        a_T=1.0, a_T_spec=1.0, a_T_target=1.0)
            for s in TUNE:
                jobs.append((base, s, adamw_maker(lr, 0.0), 1.0))
    return run_nets(rec, jobs)


def adam_picked_lr():
    """Per task: lr with the highest mean dense val over tuning seeds at lambda 0 (ties: smaller lr)."""
    rows = [r for r in C.read_jsonl('e8a_adamtune') if r['kind'] == 'net' and 'error' not in r]
    out = {}
    for task in TASKS:
        cand = []
        for lr in ADAM_LRS:
            v = [r['val'] for r in rows if r['task'] == task and r['lr'] == lr]
            if len(v) == len(TUNE):
                cand.append((-float(np.mean(v)), lr, float(np.mean(v))))
        if len(cand) == len(ADAM_LRS):
            cand.sort()
            out[task] = (cand[0][1], cand[0][2], {c[1]: c[2] for c in cand})
    return out


def cmd_adam(part, tasks, ids, seeds):
    rec = C.Recorder('e8a_adam_' + part, CODE_PATHS)
    print('code', rec.code, flush=True)
    picks = adam_picked_lr()
    jobs = []
    for task in tasks:
        lr, val, allv = picks[task]
        _, T, _ = picked_recipes()[task]
        print('adam pick', task, lr, round(val, 4), allv, flush=True)
        for did, lam, a_T, tg in adam_grid(task, lr):
            if ids != 'all' and did not in ids:
                continue
            base = dict(task=task, opt='adamw', decay_id=did, lam=lam, lr=lr, steps=T, stage='grid', a_T=a_T,
                        a_T_spec=aT_adamw(lr, lam, T), a_T_target=tg, lr_pick_vals=allv)
            for s in seeds:
                jobs.append((base, s, adamw_maker(lr, lam), a_T))
    return run_nets(rec, jobs)


def cmd_grid():
    rec = C.Recorder('e8a_grid', CODE_PATHS)
    for task in TASKS:
        eta, T, _ = picked_recipes()[task]
        for did, lam, a_T, tg in sgd_grid(task):
            rec.write(kind='grid', opt='sgd', task=task, lr=eta, steps=T, decay_id=did, lam=lam, a_T=a_T, target=tg)
            print('sgd', task, eta, T, did, lam, f'{a_T:.6g}', flush=True)
        for lr in ADAM_LRS:
            for did, lam, a_T, tg in adam_grid(task, lr):
                rec.write(kind='grid', opt='adamw', task=task, lr=lr, steps=T, decay_id=did, lam=lam, a_T=a_T,
                          a_T_spec=aT_adamw(lr, lam, T), target=tg)
                print('adamw', task, lr, T, did, lam, f'{a_T:.6g}', f'{aT_adamw(lr, lam, T):.6g}', flush=True)
    return 0


def cmd_selftest():
    rec = C.Recorder('e8a_selftest', CODE_PATHS)
    ok = True
    # worked examples of the SPEC
    ex = [('digits10', 1e-3, 0.301), ('digits10', 1e-2, 4.4e-6), ('digits10', 3e-2, 6.0e-18), ('global', 1e-3, 0.134)]
    for task, lam, want in ex:
        eta, T, _ = picked_recipes()[task]
        got = aT_sgd(eta, MU, lam, T)
        good = abs(got - want) / want < 0.01
        ok &= good
        rec.write(kind='worked_example', task=task, lam=lam, want=want, got=got, ok=good)
        print('worked example', task, lam, want, f'{got:.4g}', good, flush=True)
    # train_record_opt with E7a's SGD == train_record_wd bit for bit
    for task in TASKS:
        eta, T, _ = picked_recipes()[task]
        D = C.TASKS[task](0)
        wd = 1e-3
        m1, W01, Sh1, Sg1 = train_record_wd(D, [64] * 5, eta, T, 0, wd)
        m2, W02, Sh2, Sg2 = train_record_opt(D, [64] * 5, T, 0,
                                             lambda p: torch.optim.SGD(p, lr=eta, momentum=MU, weight_decay=wd))
        same = all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
        same &= all(torch.equal(a, b) for a, b in zip(Sh1 + Sg1 + W01, Sh2 + Sg2 + W02))
        ok &= same
        rec.write(kind='train_equal', task=task, wd=wd, seed=0, equal=bool(same))
        print('train_record_opt == train_record_wd', task, same, flush=True)
    print('SELFTEST', 'PASS' if ok else 'FAIL', flush=True)
    return 0 if ok else 1


def pure_decay(task, seed, opt_name, lr, lam, T, dtype):
    D = C.TASKS[task](seed)
    m = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    if dtype == 'float64':
        m = m.double()
    W0 = [L.weight.detach().clone().double() for L in m.layers]
    if opt_name == 'sgd':
        opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=MU, weight_decay=lam)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=lam)
    for _ in range(T):
        for p in m.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
    Ws = [L.weight.detach().double() for L in m.layers]
    return Ws, W0, [float(L.bias.detach().abs().max()) for L in m.layers]


def rel_err(Ws, W0, a):
    return [float((w - a * w0).norm() / (a * w0).norm()) for w, w0 in zip(Ws, W0)]


def cmd_check1():
    """Built-in check 1. SGD: every non-zero decay of the task's grid. AdamW: every lr of the grid x every
    non-zero target. float32 (as trained) and float64. Seed 0. Pass: max layer relative error < 1e-5."""
    rec = C.Recorder('e8a_check1', CODE_PATHS)
    tol = 1e-5
    summary = {}
    for task in TASKS:
        eta, T, _ = picked_recipes()[task]
        for dtype in ('float32', 'float64'):
            for did, lam, a_T, tg in sgd_grid(task):
                if lam == 0:
                    continue
                Ws, W0, bmax = pure_decay(task, 0, 'sgd', eta, lam, T, dtype)
                e = rel_err(Ws, W0, a_T)
                rec.write(kind='check1', task=task, opt='sgd', dtype=dtype, decay_id=did, lr=eta, lam=lam, steps=T,
                          a_T=a_T, rel_err=e, max_rel_err=max(e), bias_absmax=bmax, ok=max(e) < tol)
                summary.setdefault(('sgd', dtype, 'recurrence'), []).append(max(e))
                print('check1 sgd', task, dtype, did, lam, f'a_T {a_T:.4g}', f'max rel err {max(e):.2e}', flush=True)
            for lr in ADAM_LRS:
                for did, lam, a32, tg in adam_grid(task, lr):
                    if lam == 0:
                        continue
                    a64 = aT_adamw(lr, lam, T)
                    Ws, W0, bmax = pure_decay(task, 0, 'adamw', lr, lam, T, dtype)
                    e64 = rel_err(Ws, W0, a64)
                    e32 = rel_err(Ws, W0, a32)
                    rec.write(kind='check1', task=task, opt='adamw', dtype=dtype, decay_id=did, lr=lr, lam=lam,
                              steps=T, a_T_spec=a64, a_T_f32=a32, rel_err_spec=e64, rel_err_f32=e32,
                              max_rel_err_spec=max(e64), max_rel_err_f32=max(e32), bias_absmax=bmax,
                              ok_spec=max(e64) < tol, ok_f32=max(e32) < tol)
                    summary.setdefault(('adamw', dtype, 'spec (1-eta lam)^T'), []).append(max(e64))
                    summary.setdefault(('adamw', dtype, 'fl32(1-eta lam)^T'), []).append(max(e32))
                    print('check1 adamw', task, dtype, lr, did, lam, f'a_T spec {a64:.5g} f32 {a32:.5g}',
                          f'max rel err spec {max(e64):.2e} f32 {max(e32):.2e}', flush=True)
    for k, v in summary.items():
        print('SUMMARY', k, 'runs', len(v), 'max rel err', f'{max(v):.2e}', 'PASS' if max(v) < tol else 'FAIL',
              flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cmd = argv[1]
    if cmd == 'selftest':
        return cmd_selftest()
    if cmd == 'check1':
        return cmd_check1()
    if cmd == 'grid':
        return cmd_grid()
    if cmd == 'sgd':
        part, tasks, ids, seeds = argv[2], argv[3].split(','), argv[4], seeds_of(argv[5])
        return 1 if cmd_sgd(part, tasks, ids if ids == 'all' else ids.split(','), seeds) else 0
    if cmd == 'adamtune':
        return 1 if cmd_adamtune(argv[2].split(',')) else 0
    if cmd == 'adam':
        part, tasks, ids, seeds = argv[2], argv[3].split(','), argv[4], seeds_of(argv[5])
        return 1 if cmd_adam(part, tasks, ids if ids == 'all' else ids.split(','), seeds) else 0
    raise SystemExit(f'unknown command {cmd}')


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
