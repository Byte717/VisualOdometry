"""E8c (SPEC_E8c.md): is "the trained W keeps about one W_0 in the K-FAC metric" an artifact?

Retrains E8a's SGD nets (decays 0, 1e-3, 1e-2, 3e-2; final seeds 0-9; digits10, planted, global) with
e7a_sweep.train_record_wd (E7a's / E8a's trainer, deterministic) and measures, per layer l and reference V
(V = W_0 = the net's own init, or V = W_0' = the same layer of common.MLP(..., seed=50000 + s)):

  c_plain(V)                 = <W, V> / |V|^2
  c_KFAC(V; delta, window)   = tr(S_g' W S_h' V^T) / tr(S_g' V S_h' V^T),  S' = S + delta * mean(diag S) * I,
                               delta in {0, 1e-3, 1e-2, 1e-1};
                               window 'traj30' = the moments train_record_wd records over the last 30% of steps;
                               window 'final'  = S_h = mean_i h_i h_i^T, S_g = mean_i d_i d_i^T at the final
                               weights over the whole training set (true labels).
  c_EF(V)                    = sum_i (d_i^T W h_i)(d_i^T V h_i) / sum_i (d_i^T V h_i)^2  (true labels)
  c_TF(V)                    = the same sum over i and 8 label draws r from the model's own predictive
                               distribution (softmax, or sigmoid for the binary tasks), generator seed 120000 + s
  c_TFx(V) (exploratory)     = the exact expectation of c_TF's sums over the predictive distribution
                               (sum over classes weighted by p_ik), to show the size of the 8-draw noise.
  c_e8apath (check)          = E8a's own formula: <B W A, B W_0 A> / |B W_0 A|^2 with (A, B) = sqrt_pair at
                               damping 0.01 on the traj30 moments, rounded to fp32 (e8a_run.measure).

h_i = the layer's input for training example i; d_i = gradient of example i's loss with respect to the layer's
pre-activation (the same convention as train_record_wd's hook: batch-mean gradient x batch size). The final-window
quantities are computed on a float64 copy of the final float32 net (so that p_y close to 1 does not round the true
class gradient to 0).

The trace form equals E8a's |B W A|-inner product when A, B are the symmetric square roots of the damped moments:
<B W A, B V A> = tr(A W^T B B V A) = tr(W^T S_g' V S_h') = tr(S_g' W S_h' V^T).

Usage (from code/):
  e8c_run.py selftest                     synthetic and per-example-gradient checks -> results/e8c_selftest.jsonl
  e8c_run.py nets <part> <tasks> [decay ids|all] [seeds]  -> results/e8c_nets_<part>.jsonl
  e8c_run.py curve                        exploratory: digits10, decay 3e-2, seeds 0-2, weights at every 10% of the
                                          steps, measured in the final net's traj30 metric -> results/e8c_curve.jsonl
Nets whose 'net' row already exists in the output file are skipped (resume). All rows of one net are computed
first and then written (net row first), so a crash never leaves half a net.
"""
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

import common as C
import e8a_run as R
from e6c_kfac import picked_recipes, sqrt_pair
from e7a_sweep import train_record_wd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_PATHS = [os.path.join(HERE, f) for f in ('e8c_run.py', 'common.py', 'e6c_kfac.py', 'e6d_alloc.py',
                                               'e7a_sweep.py', 'e7b_lib.py', 'e8a_run.py')]
TASKS = ['digits10', 'planted', 'global']
DECAY_IDS = ['wd0', 'wd0.001', 'wd0.01', 'wd0.03']
FINAL = list(range(10))
DELTAS = [0.0, 1e-3, 1e-2, 1e-1]
WINDOWS = ['traj30', 'final']
NULL_OFFSET = 50000
TF_OFFSET = 120000
TF_DRAWS = 8
CHANCE = {'digits10': 0.1, 'planted': 0.5, 'global': 0.5}
COLLAPSE_MARGIN = 0.05
WIDTHS = [64] * 5


# ----------------------------------------------------------------------------- metric helpers (float64)

def damp(S, delta):
    S = S.double()
    if delta == 0:
        return S
    return S + delta * torch.diagonal(S).mean() * torch.eye(len(S), dtype=S.dtype)


def ratio(num, den):
    """(value, error). Undefined (value None) when the denominator is not a positive finite number."""
    if not (np.isfinite(num) and np.isfinite(den)) or den <= 0:
        return None, f'undefined: num={num!r} den={den!r}'
    return num / den, None


def kfac_trace(W, V, Sh, Sg, delta):
    """tr(S_g' W S_h' V^T) and tr(S_g' V S_h' V^T)."""
    Shd, Sgd = damp(Sh, delta), damp(Sg, delta)
    num = float(((Sgd @ W @ Shd) * V).sum())
    den = float(((Sgd @ V @ Shd) * V).sum())
    return num, den


def e8a_path(W, V, Sh, Sg):
    """E8a's c_l, exactly as e8a_run.measure: sqrt_pair at 0.01, fp32-rounded."""
    A, _ = sqrt_pair(Sh)
    B, _ = sqrt_pair(Sg)
    K0 = B @ V @ A
    KW = B @ W @ A
    den = float((K0 * K0).sum())
    num = float((KW * K0).sum())
    return (float(np.float32(num / den)) if den > 0 else 0.0), num, den


def per_example_forward(m, X):
    """Float64 copy of m; returns (out, zs, hs) with zs the pre-activations (graph kept) and hs the layer inputs."""
    m64 = C.MLP(m.layers[0].in_features, [L.out_features for L in m.layers[:-1]], m.layers[-1].out_features, seed=0)
    m64.load_state_dict(m.state_dict())
    m64 = m64.double()
    for p in m64.parameters():
        p.requires_grad_(False)
    x = X.double()
    hs, zs = [], []
    nL = len(m64.layers)
    for i, L in enumerate(m64.layers):
        hs.append(x)
        z = L(x).detach().requires_grad_(True) if i == 0 else L(x)
        zs.append(z)
        x = F.relu(z) if i < nL - 1 else z
    out = x
    return out, zs, hs


def output_grads(out, n_out, y):
    """Gradient of each example's loss (label y) with respect to the output logits, per example."""
    with torch.no_grad():
        if n_out == 1:
            s = torch.sigmoid(out.squeeze(-1))
            return (s - y.double()).unsqueeze(-1)
        p = torch.softmax(out, -1)
        return p - F.one_hot(y, n_out).double()


def vjp_all(out, zs, e):
    """Per-example d_i for every layer: the vector-Jacobian product of out with e (examples independent)."""
    gs = torch.autograd.grad(out, zs, grad_outputs=e, retain_graph=True)
    return [g.detach() for g in gs]


def bilinear(Dl, Hl, W):
    """Vector over examples of d_i^T W h_i."""
    return ((Dl @ W) * Hl).sum(1)


# ----------------------------------------------------------------------------- one net

def net_rows(task, did, lam, eta, T, a_T, s, D, e8a, collect_curve=False):
    t0 = time.time()
    out_snaps = {}
    if collect_curve:
        m, W0, Sh, Sg = train_with_snapshots(D, eta, T, s, lam, out_snaps)
    else:
        m, W0, Sh, Sg = train_record_wd(D, WIDTHS, eta, T, s, lam)
    train_s = time.time() - t0
    va, vl = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])
    te, tl = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])
    tra, trl = C.evaluate(m, D['Xtr'], D['ytr'], D['n_out'])
    nL = len(m.layers)
    base = dict(task=task, opt='sgd', decay_id=did, lam=lam, lr=eta, steps=T, momentum=R.MU, a_T=a_T, seed=s,
                null_seed=NULL_OFFSET + s, tf_seed=TF_OFFSET + s, tf_draws=TF_DRAWS)
    collapsed = bool(tra < CHANCE[task] + COLLAPSE_MARGIN)
    net = dict(base, kind='net', val=va, test=te, val_loss=vl, test_loss=tl, train_acc=tra, train_loss=trl,
               collapsed=collapsed, collapse_rule=f'train_acc < {CHANCE[task]} + {COLLAPSE_MARGIN}',
               train_s=round(train_s, 2))
    finite = all(bool(torch.isfinite(p).all()) for p in m.parameters()) and \
        all(bool(torch.isfinite(x).all()) for x in Sh + Sg)
    net['diverged'] = not finite
    # check against E8a's records
    if e8a is not None:
        net.update(e8a_found=True, eq_test=(e8a['test'] == te), eq_val=(e8a['val'] == va),
                   eq_train_acc=(e8a['train_acc'] == tra), eq_train_loss=(e8a['train_loss'] == trl),
                   e8a_c=e8a['c'], e8a_code=e8a['code'])
    else:
        net.update(e8a_found=False)
    rows = []
    with torch.no_grad():
        Ws = [L.weight.detach().double() for L in m.layers]
        W0d = [w.double() for w in W0]
        null = C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=NULL_OFFSET + s)
        W0n = [L.weight.detach().double() for L in null.layers]
    refs = {'W0': W0d, 'W0null': W0n}
    shapes = [list(w.shape) for w in Ws]

    def add(layer, metric, ref, delta, window, num, den, value=None, err=None, **extra):
        if value is None and err is None:
            value, err = ratio(num, den)
        row = dict(base, kind='c', layer=layer, shape=shapes[layer], hidden=(1 <= layer <= nL - 2), metric=metric,
                   reference=ref, ref_seed=(s if ref == 'W0' else NULL_OFFSET + s), delta=delta, window=window,
                   value=value, num=num, den=den, collapsed=collapsed, **extra)
        if err is not None:
            row['error'] = err
        rows.append(row)

    # final-window per-example quantities
    t1 = time.time()
    out, zs, hs = per_example_forward(m, D['Xtr'])
    n_out = D['n_out']
    e_true = output_grads(out, n_out, D['ytr'])
    d_true = vjp_all(out, zs, e_true)
    hs = [h.detach() for h in hs]
    N = len(D['Xtr'])
    Sh_f = [h.T @ h / N for h in hs]
    Sg_f = [d.T @ d / N for d in d_true]
    # 8 draws from the model's predictive distribution, and the exact expectation over it (exploratory):
    # the bilinear sums are accumulated per (layer, reference) as each draw / class is processed.
    g = torch.Generator().manual_seed(TF_OFFSET + s)
    with torch.no_grad():
        if n_out == 1:
            prob = torch.sigmoid(out.squeeze(-1))
        else:
            prob = torch.softmax(out, -1)
    acc_tf = {(l, ref): [0.0, 0.0] for l in range(nL) for ref in refs}
    acc_tfx = {(l, ref): [0.0, 0.0] for l in range(nL) for ref in refs}

    def accumulate(acc, dd, wk=None):
        with torch.no_grad():
            for l in range(nL):
                bw = bilinear(dd[l], hs[l], Ws[l])
                for ref, Vs in refs.items():
                    bv = bilinear(dd[l], hs[l], Vs[l])
                    if wk is None:
                        acc[(l, ref)][0] += float((bw * bv).sum())
                        acc[(l, ref)][1] += float((bv * bv).sum())
                    else:
                        acc[(l, ref)][0] += float((wk * bw * bv).sum())
                        acc[(l, ref)][1] += float((wk * bv * bv).sum())

    for r in range(TF_DRAWS):
        if n_out == 1:
            ys = torch.bernoulli(prob.float(), generator=g).long()
        else:
            ys = torch.multinomial(prob.float(), 1, replacement=True, generator=g).squeeze(-1)
        accumulate(acc_tf, vjp_all(out, zs, output_grads(out, n_out, ys)))
    classes = [0, 1] if n_out == 1 else list(range(n_out))
    for k in classes:
        yk = torch.full((N,), k, dtype=torch.long)
        if n_out == 1:
            wk = prob.detach() if k == 1 else 1 - prob.detach()
        else:
            wk = prob.detach()[:, k]
        accumulate(acc_tfx, vjp_all(out, zs, output_grads(out, n_out, yk)), wk)
    final_s = time.time() - t1
    with torch.no_grad():
        for l in range(nL):
            W = Ws[l]
            for ref, Vs in refs.items():
                V = Vs[l]
                # plain
                add(l, 'plain', ref, None, None, float((W * V).sum()), float((V * V).sum()))
                # K-FAC, both windows, every delta
                for window, (Shl, Sgl) in (('traj30', (Sh[l], Sg[l])), ('final', (Sh_f[l], Sg_f[l]))):
                    for delta in DELTAS:
                        num, den = kfac_trace(W, V, Shl, Sgl, delta)
                        add(l, 'kfac', ref, delta, window, num, den,
                            mean_diag_Sh=float(torch.diagonal(Shl).mean()),
                            mean_diag_Sg=float(torch.diagonal(Sgl).mean()))
                # E8a's own path (check), traj30, damping 0.01
                c8, num8, den8 = e8a_path(W, V, Sh[l], Sg[l])
                add(l, 'kfac_e8apath', ref, 0.01, 'traj30', num8, den8, value=c8 if den8 > 0 else None,
                    err=None if den8 > 0 else 'undefined: den<=0',
                    eq_e8a=(bool(e8a is not None and e8a['c'][l] == c8) if ref == 'W0' else None))
                # empirical Fisher, true labels
                bw, bv = bilinear(d_true[l], hs[l], W), bilinear(d_true[l], hs[l], V)
                add(l, 'ef', ref, None, 'final', float((bw * bv).sum()), float((bv * bv).sum()),
                    n_examples=N, top1_share=float((bv * bv).max() / (bv * bv).sum()) if float((bv * bv).sum()) > 0
                    else None)
                # true Fisher, 8 draws
                num, den = acc_tf[(l, ref)]
                add(l, 'tf', ref, None, 'final', num, den, n_examples=N)
                # exact expectation (exploratory)
                num, den = acc_tfx[(l, ref)]
                add(l, 'tf_exact', ref, None, 'final', num, den, n_examples=N, exploratory=True)
    net.update(final_s=round(final_s, 2), total_s=round(time.time() - t0, 2), n_rows=len(rows))
    curve = []
    if collect_curve:
        curve = curve_rows(base, out_snaps, W0d, W0n, Sh, Sg, Ws, eta, lam, T)
    return [net] + rows, curve


# ----------------------------------------------------------------------------- exploratory curve

def train_with_snapshots(D, eta, T, s, lam, snaps, frac=0.1):
    """train_record_wd unchanged; common.sgd_steps is wrapped for this call only to copy the weights every
    10% of the steps (the wrapper calls the original hook first and does not touch the model)."""
    every = int(round(frac * T))
    orig = C.sgd_steps

    def patched(model, X, y, n_out, batches, steps, lr, momentum=0.9, opt=None, hook=None):
        def h2(st, mm):
            if hook is not None:
                hook(st, mm)
            if (st + 1) % every == 0:
                snaps[st + 1] = [L.weight.detach().double().clone() for L in mm.layers]
        return orig(model, X, y, n_out, batches, steps, lr, momentum=momentum, opt=opt, hook=h2)

    C.sgd_steps = patched
    try:
        m, W0, Sh, Sg = train_record_wd(D, WIDTHS, eta, T, s, lam)
    finally:
        C.sgd_steps = orig
    snaps[0] = [w.double().clone() for w in W0]
    return m, W0, Sh, Sg


def curve_rows(base, snaps, W0d, W0n, Sh, Sg, Ws, eta, lam, T):
    rows = []
    for step in sorted(snaps):
        Wt = snaps[step]
        a_t = R.aT_sgd(eta, R.MU, lam, step)
        same_final = (step == T) and all(torch.equal(a, b) for a, b in zip(Wt, Ws))
        for l in range(len(Wt)):
            for ref, Vs in (('W0', W0d), ('W0null', W0n)):
                V = Vs[l]
                cp, ep = ratio(float((Wt[l] * V).sum()), float((V * V).sum()))
                num, den = kfac_trace(Wt[l], V, Sh[l], Sg[l], 0.01)
                ck, ek = ratio(num, den)
                rows.append(dict(base, kind='curve', exploratory=True, step=step, frac=step / T, a_t=a_t, layer=l,
                                 hidden=(1 <= l <= len(Wt) - 2), reference=ref, c_plain=cp, c_kfac=ck,
                                 kfac_delta=0.01, kfac_window='traj30 of the final net',
                                 final_equals_model=(same_final if step == T else None),
                                 **({'error': ep or ek} if (ep or ek) else {})))
    return rows


# ----------------------------------------------------------------------------- drivers

def e8a_nets():
    out = {}
    for name in ('e8a_sgd_a', 'e8a_sgd_b'):
        for r in C.read_jsonl(name):
            if r['kind'] == 'net' and 'error' not in r:
                out[(r['task'], r['decay_id'], r['seed'])] = r
    return out


def done_nets(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get('kind') == 'net':
                        done.add((r['task'], r['decay_id'], r['seed']))
    return done


def grid(task):
    return {did: (lam, a_T) for did, lam, a_T, _ in R.sgd_grid(task) if did in DECAY_IDS}


def cmd_nets(part, tasks, ids, seeds):
    rec = C.Recorder('e8c_nets_' + part, CODE_PATHS)
    print('code', rec.code, flush=True)
    old = e8a_nets()
    done = done_nets(rec.path)
    n_err = 0
    for task in tasks:
        eta, T, _ = picked_recipes()[task]
        gr = grid(task)
        for did in ids:
            lam, a_T = gr[did]
            for s in seeds:
                if (task, did, s) in done:
                    continue
                try:
                    D = C.TASKS[task](s)
                    rows, _ = net_rows(task, did, lam, eta, T, a_T, s, D, old.get((task, did, s)))
                except Exception as e:  # recorded, not hidden
                    n_err += 1
                    rec.write(kind='net', task=task, decay_id=did, lam=lam, lr=eta, steps=T, a_T=a_T, seed=s,
                              error=repr(e), tb=traceback.format_exc())
                    print('ERROR', task, did, s, repr(e), flush=True)
                    continue
                for r in rows:
                    rec.write(**r)
                net = rows[0]
                hid = [r for r in rows[1:] if r['hidden'] and r['reference'] == 'W0' and r['metric'] == 'kfac'
                       and r['delta'] == 0.01 and r['window'] == 'traj30' and r['value'] is not None]
                hidn = [r for r in rows[1:] if r['hidden'] and r['reference'] == 'W0null' and r['metric'] == 'kfac'
                        and r['delta'] == 0.01 and r['window'] == 'traj30' and r['value'] is not None]
                eq8 = [r['eq_e8a'] for r in rows[1:] if r['metric'] == 'kfac_e8apath' and r['reference'] == 'W0']
                print(task, did, s, 'test', round(net['test'], 4), 'eq', net.get('eq_test'), 'c_eq', sum(eq8),
                      '/', len(eq8), 'coll', net['collapsed'],
                      'cK(W0)', round(float(np.mean([r['value'] for r in hid])), 3) if hid else None,
                      'cK(W0null)', round(float(np.mean([r['value'] for r in hidn])), 3) if hidn else None,
                      'undef', sum('error' in r for r in rows[1:]), 't', net['total_s'], flush=True)
    print('errors', n_err, flush=True)
    return n_err


def cmd_curve():
    rec = C.Recorder('e8c_curve', CODE_PATHS)
    print('code', rec.code, flush=True)
    old = e8a_nets()
    task, did = 'digits10', 'wd0.03'
    eta, T, _ = picked_recipes()[task]
    lam, a_T = grid(task)[did]
    n_err = 0
    done = set()
    if os.path.exists(rec.path):
        for r in C.read_jsonl('e8c_curve'):
            if r.get('kind') == 'curve_net':
                done.add(r['seed'])
    for s in (0, 1, 2):
        if s in done:
            continue
        try:
            D = C.TASKS[task](s)
            rows, curve = net_rows(task, did, lam, eta, T, a_T, s, D, old.get((task, did, s)), collect_curve=True)
        except Exception as e:
            n_err += 1
            rec.write(kind='curve_net', task=task, decay_id=did, seed=s, error=repr(e), tb=traceback.format_exc())
            print('ERROR', s, repr(e), flush=True)
            continue
        net = rows[0]
        fin = [r for r in curve if r['step'] == T and r['layer'] == 0 and r['reference'] == 'W0']
        rec.write(kind='curve_net', task=task, decay_id=did, seed=s, test=net['test'], eq_test=net.get('eq_test'),
                  final_equals_model=fin[0]['final_equals_model'] if fin else None, n_snapshots=len(
                      {r['step'] for r in curve}), exploratory=True)
        for r in curve:
            rec.write(**r)
        for st in sorted({r['step'] for r in curve}):
            hk = [r['c_kfac'] for r in curve if r['step'] == st and r['hidden'] and r['reference'] == 'W0']
            hp = [r['c_plain'] for r in curve if r['step'] == st and r['hidden'] and r['reference'] == 'W0']
            print('curve', s, st, 'a_t', f"{curve[[r['step'] for r in curve].index(st)]['a_t']:.3g}",
                  'c_plain', round(float(np.mean(hp)), 3), 'c_kfac', round(float(np.mean(hk)), 3), flush=True)
    print('errors', n_err, flush=True)
    return n_err


# ----------------------------------------------------------------------------- self-test

def cmd_selftest():
    rec = C.Recorder('e8c_selftest', CODE_PATHS)
    ok_all = True
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(7)
    # 1. trace form == E8a's square-root form at damping 0.01 (random PSD moments, rank-deficient included)
    for trial in range(5):
        m, n = 7, 5
        Xh = torch.randn(40 if trial else 3, n, generator=gen, dtype=torch.float64)
        Xg = torch.randn(40 if trial else 2, m, generator=gen, dtype=torch.float64)
        Sh, Sg = Xh.T @ Xh / len(Xh), Xg.T @ Xg / len(Xg)
        W = torch.randn(m, n, generator=gen, dtype=torch.float64)
        V = torch.randn(m, n, generator=gen, dtype=torch.float64)
        num, den = kfac_trace(W, V, Sh, Sg, 0.01)
        A, _ = sqrt_pair(Sh)
        B, _ = sqrt_pair(Sg)
        num2 = float(((B @ W @ A) * (B @ V @ A)).sum())
        den2 = float(((B @ V @ A) ** 2).sum())
        rel = abs(num / den - num2 / den2) / abs(num2 / den2)
        ok = rel < 1e-10
        ok_all &= ok
        rec.write(kind='selftest', test='trace_vs_sqrt', trial=trial, rel_diff=rel, ok=ok)
        print('trace form vs sqrt form', trial, f'{rel:.2e}', ok, flush=True)
    # 2. per-example d_i h_i^T equals the autograd gradient of example i's loss w.r.t. W_l (true label),
    #    on an untrained and a briefly trained net, every task
    for task in TASKS:
        D = C.TASKS[task](0)
        eta, T, _ = picked_recipes()[task]
        for steps in (0, 200):
            if steps:
                m, _, _, _ = train_record_wd(D, WIDTHS, eta, steps, 0, 1e-3)
            else:
                m = C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=0)
            out, zs, hs = per_example_forward(m, D['Xtr'])
            e = output_grads(out, D['n_out'], D['ytr'])
            ds = vjp_all(out, zs, e)
            m64 = C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=0)
            m64.load_state_dict(m.state_dict())
            m64 = m64.double()
            worst = 0.0
            for i in (0, 1, 2, 17, len(D['Xtr']) - 1):
                m64.zero_grad()
                o = m64(D['Xtr'][i:i + 1].double())
                lossi = C.loss_fn(o, D['ytr'][i:i + 1], D['n_out'])
                lossi.backward()
                for l, L in enumerate(m64.layers):
                    G = torch.outer(ds[l][i], hs[l][i].detach())
                    ref = L.weight.grad
                    scale = max(float(ref.abs().max()), 1e-300)
                    worst = max(worst, float((G - ref).abs().max()) / scale)
            ok = worst < 1e-9
            ok_all &= ok
            rec.write(kind='selftest', test='per_example_grad', task=task, steps=steps, worst_rel=worst, ok=ok)
            print('per-example gradient', task, steps, f'{worst:.2e}', ok, flush=True)
            # 3. exact predictive expectation vs many draws (subset of 300 examples, 400 draws)
            sub = slice(0, 300)
            with torch.no_grad():
                prob = torch.sigmoid(out.squeeze(-1)) if D['n_out'] == 1 else torch.softmax(out, -1)
            l = 2
            W = torch.randn(64, 64, generator=gen, dtype=torch.float64)
            V = torch.randn(64, 64, generator=gen, dtype=torch.float64)
            classes = [0, 1] if D['n_out'] == 1 else list(range(D['n_out']))
            ex_num = ex_den = 0.0
            for k in classes:
                dk = vjp_all(out, zs, output_grads(out, D['n_out'], torch.full((len(D['Xtr']),), k,
                                                                               dtype=torch.long)))
                wk = (prob if k == 1 else 1 - prob) if D['n_out'] == 1 else prob[:, k]
                bw, bv = bilinear(dk[l][sub], hs[l][sub].detach(), W), bilinear(dk[l][sub], hs[l][sub].detach(), V)
                ex_num += float((wk[sub] * bw * bv).sum())
                ex_den += float((wk[sub] * bv * bv).sum())
            g2 = torch.Generator().manual_seed(3)
            mc_num = mc_den = 0.0
            for r in range(400):
                ys = (torch.bernoulli(prob.float(), generator=g2).long() if D['n_out'] == 1 else
                      torch.multinomial(prob.float(), 1, replacement=True, generator=g2).squeeze(-1))
                dr = vjp_all(out, zs, output_grads(out, D['n_out'], ys))
                bw, bv = bilinear(dr[l][sub], hs[l][sub].detach(), W), bilinear(dr[l][sub], hs[l][sub].detach(), V)
                mc_num += float((bw * bv).sum()) / 400
                mc_den += float((bv * bv).sum()) / 400
            rel_den = abs(mc_den - ex_den) / ex_den if ex_den > 0 else None
            ok = rel_den is not None and rel_den < 0.05
            ok_all &= ok
            rec.write(kind='selftest', test='tf_exact_vs_mc400', task=task, steps=steps, exact_den=ex_den,
                      mc_den=mc_den, rel_den=rel_den, exact_c=ex_num / ex_den if ex_den > 0 else None,
                      mc_c=mc_num / mc_den if mc_den > 0 else None, ok=ok)
            print('exact vs 400 draws (den)', task, steps, rel_den, ok, flush=True)
    # 4. the snapshot wrapper leaves training unchanged
    D = C.TASKS['digits10'](0)
    eta, T, _ = picked_recipes()['digits10']
    snaps = {}
    m1, W01, Sh1, Sg1 = train_with_snapshots(D, eta, 800, 0, 3e-2, snaps)
    m2, W02, Sh2, Sg2 = train_record_wd(D, WIDTHS, eta, 800, 0, 3e-2)
    same = all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
    same &= all(torch.equal(a, b) for a, b in zip(Sh1 + Sg1, Sh2 + Sg2))
    same &= all(torch.equal(a, b.double()) for a, b in zip(snaps[800], [L.weight.detach() for L in m2.layers]))
    same &= C.sgd_steps.__name__ == 'sgd_steps'
    ok_all &= same
    rec.write(kind='selftest', test='snapshot_wrapper_bit_equal', steps=800, ok=bool(same), n_snaps=len(snaps))
    print('snapshot wrapper bit-equal', same, sorted(snaps), flush=True)
    print('SELFTEST', 'PASS' if ok_all else 'FAIL', flush=True)
    return 0 if ok_all else 1


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cmd = argv[1]
    if cmd == 'selftest':
        rc = cmd_selftest()
    elif cmd == 'nets':
        part, tasks = argv[2], argv[3].split(',')
        ids = DECAY_IDS if (argc <= 4 or argv[4] == 'all') else argv[4].split(',')
        seeds = FINAL if argc <= 5 else [int(x) for x in argv[5].split(',')]
        rc = 1 if cmd_nets(part, tasks, ids, seeds) else 0
    elif cmd == 'curve':
        rc = 1 if cmd_curve() else 0
    else:
        raise SystemExit(f'unknown command {cmd}')
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
