"""E3: does gradient "usefulness" find the compressible layers? (SPEC section E3, idea 2 core)

Modes
  grid    [seeds]   train every (lr, steps) config on the tuning seeds, record val acc, write the choice
  score   NET seeds train the chosen config with per-layer score tracking; compute the truth G and the
                    non-gradient baselines; save the state_dict under results/e3_nets/
  analyze           H3.1 / H3.2 tables from results/e3_importance.jsonl (markdown on stdout)
  smoke             tiny end-to-end run (no records)

Symbols (per weight layer l; weights only unless a name ends in _b, which adds the bias)
  g_l(t)      minibatch loss gradient actually used at SGD step t
  dtheta_l(t) theta_l(t+1) - theta_l(t)  (includes momentum)
  gn          mean_t |g_l(t)|^2 ; gn_pw = gn / #weights
  lca_tr      sum_t g_l(t) . dtheta_l(t)
  lca_va      sum_k gval_l(theta_{10k}) . (theta_{10k+10} - theta_{10k})_l   (full-val gradient, left point)
  lca_va_trap same with the average of the val gradients at both ends of the window (diagnostic)
  U = -lca    usefulness: positive = the layer's moves lowered the loss
  gsnr        late training (5 checkpoints in the last 30%): 8 minibatch gradients, per-weight
              mean^2 / var (unbiased), averaged over the layer's weights, then over checkpoints
  taylor      sum |w * gval| at the end ; fisher = sum over val examples of |per-example grad|^2
  G_rank      mean val accuracy drop when layer l ALONE is SVD-truncated to rank ceil(f * full rank),
              f in {0.05, 0.1, 0.25, 0.5}; G_prune: same with magnitude pruning to {50,75,90,95}%
              sparsity. Conv kernels are reshaped to (out, in*k*k). Larger G = less compressible.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C

NETS = {
    'mlp_digits10': ('digits10', 'mlp'),
    'mlp_planted': ('planted', 'mlp'),
    'mlp_global': ('global', 'mlp'),
    'cnn_digits10': ('digits10', 'cnn'),
}
WIDTHS = [64] * 5
LRS = (0.01, 0.03, 0.1)
STEPS = (2000, 4000)
TUNE_SEEDS = (100, 101, 102)
FINAL_SEEDS = (3, 7)  # verify_E34_r1: reduced final seed list
RANK_FRACS = (0.05, 0.1, 0.25, 0.5)
SPARSITIES = (0.5, 0.75, 0.9, 0.95)
NETDIR = os.path.join(C.ROOT, 'verify', 'E34_r1', 'nets')  # verify_E34_r1: do not overwrite the builder's nets
GRAD_SCORES = ('gn', 'gn_pw', 'U_tr', 'U_va', 'gsnr', 'taylor', 'fisher')  # SPEC scores: pool for the primary
GRAD_SCORES_B = ('U_va_trap', 'U_va_late', 'U_va_trap_late', 'gn_b', 'U_tr_b', 'U_va_b', 'taylor_b',
                 'fisher_b')  # secondary diagnostics (never used to pick the primary)
BASE_SCORES = ('idx', 'nparams', 'frob', 'srank', 'erank')
TRUTHS = ('G_rank', 'G_prune')
TRUTHS_LOSS = ('G_rank_loss', 'G_prune_loss')


# ----------------------------------------------------------------------------- models

class CNN(nn.Module):
    """conv3x3(1->16) relu, conv3x3(16->32) relu, conv3x3(32->32) relu (padding 1), flatten, linear -> n_out."""

    def __init__(self, n_out=10, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 32, 3, padding=1)
        self.fc = nn.Linear(32 * 8 * 8, n_out)
        with torch.no_grad():  # He-uniform, seeded explicitly; zero biases (same rule as common.MLP)
            for L in (self.c1, self.c2, self.c3, self.fc):
                fan_in = L.weight[0].numel()
                bound = math.sqrt(6.0 / fan_in)
                L.weight.uniform_(-bound, bound, generator=g)
                L.bias.zero_()

    def forward(self, x):
        x = x.view(-1, 1, 8, 8)
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = F.relu(self.c3(x))
        out = self.fc(x.flatten(1))
        return out.squeeze(-1) if out.shape[-1] == 1 else out

    def hidden(self, x):
        x = x.view(-1, 1, 8, 8)
        h1 = F.relu(self.c1(x))
        h2 = F.relu(self.c2(h1))
        h3 = F.relu(self.c3(h2))
        return [h1, h2, h3]


def build(net, D, seed):
    task, kind = NETS[net]
    if kind == 'mlp':
        return C.MLP(D['d_in'], WIDTHS, D['n_out'], seed=seed)
    return CNN(D['n_out'], seed=seed)


def weight_layers(model):
    if isinstance(model, CNN):
        return [model.c1, model.c2, model.c3, model.fc]
    return list(model.layers)


@torch.no_grad()
def layer_outputs(model, X):
    """Output of every weight layer: post-ReLU for hidden layers, logits (2-D) for the last."""
    hs = model.hidden(X)
    if isinstance(model, CNN):
        last = model.fc(hs[-1].flatten(1))
    else:
        last = model.layers[-1](hs[-1])
    return hs + [last]


def mat2d(W):
    return W.reshape(W.shape[0], -1)


def load_data(net, seed):
    return C.TASKS[NETS[net][0]](seed)


# ----------------------------------------------------------------------------- scores

def gsnr_scores(model, Ws, D, aux, n=8):
    grads = []
    for _ in range(n):
        b = next(aux)
        loss = C.loss_fn(model(D['Xtr'][b]), D['ytr'][b], D['n_out'])
        grads.append(torch.autograd.grad(loss, Ws))
    out = []
    for l in range(len(Ws)):
        G = torch.stack([g[l] for g in grads]).double()
        m, v = G.mean(0), G.var(0, unbiased=True)
        r = m.pow(2) / (v + 1e-30)
        out.append(float(r.mean()))
    return out


def train_scored(model, D, lr, steps, seed, score=True, log_every=0):
    """SGD(momentum 0.9), batch 64, constant lr; tracks the per-layer scores. Returns (scores, info)."""
    layers = weight_layers(model)
    nL = len(layers)
    Ws = [L.weight for L in layers]
    Bs = [L.bias for L in layers]
    P = Ws + Bs
    Xtr, ytr, Xva, yva, n_out = D['Xtr'], D['ytr'], D['Xva'], D['yva'], D['n_out']
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    batches = C.Batches(len(Xtr), 64, seed)
    aux = C.Batches(len(Xtr), 64, seed + 99991)  # separate stream: GSNR probes do not disturb training
    z = lambda: torch.zeros(nL, dtype=torch.float64)
    S = {k: z() for k in ('gn', 'gn_b', 'lca_tr', 'lca_tr_b', 'lca_va', 'lca_va_b', 'lca_va_trap', 'lca_va_trap_b',
                          'lca_va_late', 'lca_va_trap_late', 'lca_va_trap_b_late')}
    s_late = 10 * int(round(0.01 * steps))  # diagnostic: windows after the first 10% of training
    lva_late = None
    gs_list = []
    cps = sorted(set(int(round(steps * (0.7 + 0.075 * k))) for k in range(5)))

    def val_grad():
        loss = C.loss_fn(model(Xva), yva, n_out)
        return [g.detach() for g in torch.autograd.grad(loss, P)], float(loss.detach())

    model.train()
    if score:
        gv_prev, lva0 = val_grad()
        anchor = [p.detach().clone() for p in P]
    diverged = False
    for s in range(steps):
        b = next(batches)
        opt.zero_grad(set_to_none=True)
        loss = C.loss_fn(model(Xtr[b]), ytr[b], n_out)
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()
        if score:
            g = [p.grad.detach().clone() for p in P]
            old = [p.detach().clone() for p in P]
        opt.step()
        if not score:
            continue
        with torch.no_grad():
            for l in range(nL):
                dW = Ws[l] - old[l]
                dB = Bs[l] - old[nL + l]
                a = (g[l] * dW).sum().double()
                S['lca_tr'][l] += a
                S['lca_tr_b'][l] += a + (g[nL + l] * dB).sum().double()
                q = g[l].pow(2).sum().double()
                S['gn'][l] += q
                S['gn_b'][l] += q + g[nL + l].pow(2).sum().double()
        if (s + 1) % 10 == 0:
            gv, lva_now = val_grad()
            late = (s + 1 - 10) >= s_late
            if s + 1 == s_late:
                lva_late = lva_now
            with torch.no_grad():
                for l in range(nL):
                    dW = Ws[l] - anchor[l]
                    dB = Bs[l] - anchor[nL + l]
                    a = (gv_prev[l] * dW).sum().double()
                    ab = (gv_prev[nL + l] * dB).sum().double()
                    t = (0.5 * (gv_prev[l] + gv[l]) * dW).sum().double()
                    tb = (0.5 * (gv_prev[nL + l] + gv[nL + l]) * dB).sum().double()
                    S['lca_va'][l] += a
                    S['lca_va_b'][l] += a + ab
                    S['lca_va_trap'][l] += t
                    S['lca_va_trap_b'][l] += t + tb
                    if late:
                        S['lca_va_late'][l] += a
                        S['lca_va_trap_late'][l] += t
                        S['lca_va_trap_b_late'][l] += t + tb
                anchor = [p.detach().clone() for p in P]
            gv_prev = gv
        if (s + 1) in cps:
            gs_list.append(gsnr_scores(model, Ws, D, aux))
        if log_every and (s + 1) % log_every == 0:
            print(f'  step {s + 1} loss {float(loss):.4f}', flush=True)
    info = {'diverged': diverged}
    if not score:
        return None, info
    _, lva1 = val_grad()
    sc = {k: v.tolist() for k, v in S.items()}
    sc['gn'] = (S['gn'] / steps).tolist()
    sc['gn_b'] = (S['gn_b'] / steps).tolist()
    nw = [W.numel() for W in Ws]
    sc['gn_pw'] = [a / n for a, n in zip(sc['gn'], nw)]
    sc['gsnr'] = np.mean(np.array(gs_list), 0).tolist() if gs_list else [float('nan')] * nL
    info.update(val_loss_start=lva0, val_loss_end=lva1, lca_va_trap_b_sum=float(S['lca_va_trap_b'].sum()),
                lca_va_b_sum=float(S['lca_va_b'].sum()), late_start_step=s_late, val_loss_at_late_start=lva_late,
                lca_va_trap_b_late_sum=float(S['lca_va_trap_b_late'].sum()))
    return sc, info


def end_scores(model, D):
    """taylor = sum |w * gval| ; fisher = sum over val examples of squared per-example gradients."""
    from torch.func import functional_call, grad, vmap
    layers = weight_layers(model)
    nL = len(layers)
    Ws = [L.weight for L in layers]
    Bs = [L.bias for L in layers]
    loss = C.loss_fn(model(D['Xva']), D['yva'], D['n_out'])
    gv = torch.autograd.grad(loss, Ws + Bs)
    taylor = [float((W.detach() * g).abs().sum()) for W, g in zip(Ws, gv[:nL])]
    taylor_b = [t + float((B.detach() * g).abs().sum()) for t, B, g in zip(taylor, Bs, gv[nL:])]
    names = {id(p): n for n, p in model.named_parameters()}
    wn = [names[id(W)] for W in Ws]
    bn = [names[id(B)] for B in Bs]
    params = {n: p.detach() for n, p in model.named_parameters()}
    n_out = D['n_out']

    def f(pw, x, y):
        out = functional_call(model, {**params, **pw}, (x.unsqueeze(0),))
        return C.loss_fn(out, y.unsqueeze(0), n_out)

    gfn = vmap(grad(f), in_dims=(None, 0, 0))
    pw = {n: params[n] for n in wn + bn}
    fw = np.zeros(nL)
    fb = np.zeros(nL)
    X, y = D['Xva'], D['yva']
    for i in range(0, len(X), 256):
        gs = gfn(pw, X[i:i + 256], y[i:i + 256])
        for l in range(nL):
            fw[l] += float(gs[wn[l]].double().pow(2).sum())
            fb[l] += float(gs[bn[l]].double().pow(2).sum())
    return {'taylor': taylor, 'taylor_b': taylor_b, 'fisher': fw.tolist(), 'fisher_b': (fw + fb).tolist()}


def erank(A):
    """exp(entropy of normalised singular values) of the centred activation matrix (rows = samples)."""
    A = A.double()
    A = A - A.mean(0, keepdim=True)
    s = torch.linalg.svdvals(A)
    if float(s.sum()) <= 0:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def baselines(model, D):
    layers = weight_layers(model)
    outs = layer_outputs(model, D['Xva'])
    res = {'idx': [], 'nparams': [], 'frob': [], 'srank': [], 'erank': []}
    for l, (L, h) in enumerate(zip(layers, outs)):
        W = mat2d(L.weight.detach()).double()
        s = torch.linalg.svdvals(W)
        res['idx'].append(l)
        res['nparams'].append(W.numel())
        res['frob'].append(float(W.norm()))
        res['srank'].append(float(W.pow(2).sum() / s[0] ** 2))
        if h.dim() == 4:  # conv output (N, C, H, W): spatial positions are samples, channels are features
            h = h.permute(0, 2, 3, 1).reshape(-1, h.shape[1])
        res['erank'].append(erank(h))
    return res


def svd_trunc(W2, U, S, Vh, r):
    return (U[:, :r] * S[:r]) @ Vh[:r]


def prune_mag(W, sparsity):
    k = int(round(sparsity * W.numel()))
    flat = W.flatten().clone()
    if k > 0:
        idx = flat.abs().argsort()[:k]
        flat[idx] = 0
    return flat.view_as(W)


@torch.no_grad()
def truth(model, D):
    """G per layer: compress ONE layer at a time, val accuracy drop (and val loss increase)."""
    layers = weight_layers(model)
    a0, l0 = C.evaluate(model, D['Xva'], D['yva'], D['n_out'])
    out = {k: [] for k in ('G_rank', 'G_prune', 'G_rank_loss', 'G_prune_loss', 'ranks_used')}
    for L in layers:
        W0 = L.weight.detach().clone()
        W2 = mat2d(W0)
        U, S, Vh = torch.linalg.svd(W2, full_matrices=False)
        rk = min(W2.shape)
        da, dl, rs = [], [], []
        for f in RANK_FRACS:
            r = max(1, math.ceil(f * rk))
            rs.append(r)
            L.weight.copy_(svd_trunc(W2, U, S, Vh, r).view_as(W0))
            a, lo = C.evaluate(model, D['Xva'], D['yva'], D['n_out'])
            da.append(a0 - a)
            dl.append(lo - l0)
        L.weight.copy_(W0)
        out['G_rank'].append(float(np.mean(da)))
        out['G_rank_loss'].append(float(np.mean(dl)))
        out['ranks_used'].append(rs)
        da, dl = [], []
        for sp in SPARSITIES:
            L.weight.copy_(prune_mag(W0, sp))
            a, lo = C.evaluate(model, D['Xva'], D['yva'], D['n_out'])
            da.append(a0 - a)
            dl.append(lo - l0)
        L.weight.copy_(W0)
        out['G_prune'].append(float(np.mean(da)))
        out['G_prune_loss'].append(float(np.mean(dl)))
    return out, a0, l0


# ----------------------------------------------------------------------------- modes

def read_choice():
    rows = [r for r in C.read_jsonl('e3_importance') if r.get('kind') == 'choice']
    ch = {}
    for r in rows:  # last choice per net wins (there should be exactly one)
        ch[r['net']] = r
    return ch


def mode_grid(nets):
    rec = C.Recorder('verify_E34_r1', [__file__, C.__file__])
    for net in nets:
        t0 = time.time()
        res = {}
        for lr in LRS:
            for seed in TUNE_SEEDS:
                D = load_data(net, seed)
                m = build(net, D, seed)
                batches = C.Batches(len(D['Xtr']), 64, seed)
                opt = None
                done = 0
                for T in STEPS:
                    opt = C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], batches, T - done, lr, opt=opt)
                    done = T
                    acc, loss = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])
                    res.setdefault((lr, T), []).append(acc)
                    rec.write(kind='grid', net=net, seed=seed, lr=lr, steps=T, val_acc=acc, val_loss=loss)
        best = None
        for (lr, T), accs in res.items():
            key = (round(float(np.mean(accs)), 6), -T, -lr)  # ties: fewer steps, then smaller lr
            if best is None or key > best[0]:
                best = (key, lr, T)
        table = {f'lr={lr},steps={T}': float(np.mean(a)) for (lr, T), a in res.items()}
        rec.write(kind='choice', net=net, lr=best[1], steps=best[2], mean_val_acc=best[0][0], table=table,
                  seconds=round(time.time() - t0, 1))
        print(net, 'choice lr', best[1], 'steps', best[2], 'mean val', best[0][0], table, flush=True)
    return 0


def mode_score(net, seeds):
    rec = C.Recorder('verify_E34_r1', [__file__, C.__file__])
    ch = read_choice()[net]
    lr, steps = ch['lr'], ch['steps']
    os.makedirs(NETDIR, exist_ok=True)
    for seed in seeds:
        t0 = time.time()
        D = load_data(net, seed)
        m = build(net, D, seed)
        sc, info = train_scored(m, D, lr, steps, seed)
        t_train = time.time() - t0
        sc.update(end_scores(m, D))
        sc['U_tr'] = [-x for x in sc['lca_tr']]
        sc['U_tr_b'] = [-x for x in sc['lca_tr_b']]
        sc['U_va'] = [-x for x in sc['lca_va']]
        sc['U_va_b'] = [-x for x in sc['lca_va_b']]
        sc['U_va_trap'] = [-x for x in sc['lca_va_trap']]
        sc['U_va_late'] = [-x for x in sc['lca_va_late']]
        sc['U_va_trap_late'] = [-x for x in sc['lca_va_trap_late']]
        base = baselines(m, D)
        tr, va_acc, va_loss = truth(m, D)
        final = seed in FINAL_SEEDS
        te_acc = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0] if final else None  # test read once
        path = os.path.join(NETDIR, f'{net}_s{seed}.pt')
        torch.save(m.state_dict(), path)
        dl = info['val_loss_end'] - info['val_loss_start']
        dl_late = info['val_loss_end'] - info['val_loss_at_late_start']
        info['completeness_late_rel_err'] = abs(info['lca_va_trap_b_late_sum'] - dl_late) / max(abs(dl_late), 1e-12)
        rec.write(kind='score', net=net, seed=seed, split='final' if final else 'tune', lr=lr, steps=steps,
                  val_acc=va_acc, val_loss=va_loss, test_acc=te_acc, params=C.n_params(m),
                  layer_shapes=[list(L.weight.shape) for L in weight_layers(m)], scores=sc, baselines=base,
                  truth=tr, info=info, completeness_rel_err=abs(info['lca_va_trap_b_sum'] - dl) / max(abs(dl), 1e-12),
                  state_dict=os.path.relpath(path, C.ROOT), sec_train=round(t_train, 1),
                  sec_total=round(time.time() - t0, 1))
        print(f'{net} seed {seed} val {va_acc:.4f} test {te_acc} dLval {dl:.4f} sum lca_va_trap_b '
              f'{info["lca_va_trap_b_sum"]:.4f} G_rank {np.round(tr["G_rank"], 3).tolist()} '
              f'U_va {np.round(sc["U_va"], 3).tolist()} t {time.time() - t0:.1f}s', flush=True)
    return 0


# ----------------------------------------------------------------------------- analysis

def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float('nan')
    return C.spearman(a, b)


def get_score(r, name):
    if name in r['scores']:
        return r['scores'][name]
    return r['baselines'][name]


def fmt_ci(c, scale=1.0, nd=3):
    return f"{c['mean'] * scale:+.{nd}f} [{c['lo'] * scale:+.{nd}f}, {c['hi'] * scale:+.{nd}f}]"


def nan0(x):
    return 0.0 if (x is None or not np.isfinite(x)) else x


def mode_analyze(out_json=None):
    rows = [r for r in C.read_jsonl('e3_importance') if r.get('kind') == 'score']
    # last record per (net, seed) wins (re-runs append)
    by = {}
    for r in rows:
        by[(r['net'], r['seed'])] = r
    nets = [n for n in NETS if any(k[0] == n for k in by)]
    all_scores = GRAD_SCORES + GRAD_SCORES_B + BASE_SCORES
    summary = {'nets': {}, 'pooled': {}}
    print('# E3 analysis (auto-generated by e3_importance.py analyze)\n')
    # --- base nets
    print('## Trained nets (final seeds 0-9)\n')
    print('| net | lr | steps | val acc mean | test acc mean | completeness rel err (median) | layers |')
    print('|---|---|---|---|---|---|---|')
    for net in nets:
        fr = [by[(net, s)] for s in FINAL_SEEDS if (net, s) in by]
        print(f"| {net} | {fr[0]['lr']} | {fr[0]['steps']} | {np.mean([r['val_acc'] for r in fr]):.4f} | "
              f"{np.mean([r['test_acc'] for r in fr]):.4f} | {np.median([r['completeness_rel_err'] for r in fr]):.2e} | "
              f"{len(fr[0]['layer_shapes'])} |")
    print()
    pooled_store = {}
    for truth_name in TRUTHS + TRUTHS_LOSS:
        print(f'## Truth = {truth_name}\n')
        for net in nets:
            tune = [by[(net, s)] for s in TUNE_SEEDS if (net, s) in by]
            fin = [by[(net, s)] for s in FINAL_SEEDS if (net, s) in by]
            rho_t = {k: [sp(get_score(r, k), r['truth'][truth_name]) for r in tune] for k in all_scores}
            rho_f = {k: [sp(get_score(r, k), r['truth'][truth_name]) for r in fin] for k in all_scores}
            mt = {k: float(np.mean([nan0(x) for x in v])) for k, v in rho_t.items()}
            sign = {k: (1.0 if mt[k] >= 0 else -1.0) for k in all_scores}
            best_base = max(BASE_SCORES, key=lambda k: abs(mt[k]))
            best_grad = max(GRAD_SCORES, key=lambda k: abs(mt[k]))
            nnan = {k: int(sum(1 for x in v if not np.isfinite(x))) for k, v in rho_f.items()}
            ori = {k: [sign[k] * nan0(x) for x in v] for k, v in rho_f.items()}
            G_means = np.mean([r['truth'][truth_name] for r in fin], 0)
            print(f'### {net} (L = {len(G_means)} layers); mean G over final seeds: {np.round(G_means, 4).tolist()}\n')
            print(f'Best baseline on tuning seeds: **{best_base}** (tuning mean rho {mt[best_base]:+.3f}); '
                  f'best gradient score on tuning seeds: **{best_grad}** (tuning mean rho {mt[best_grad]:+.3f}).\n')
            print('| score | tuning mean rho | final mean raw rho [95% CI] | oriented rho | oriented minus best baseline [95% CI] | NaN seeds |')
            print('|---|---|---|---|---|---|')
            net_sum = {'best_base': best_base, 'best_grad': best_grad, 'scores': {}}
            for k in all_scores:
                raw = C.paired_ci([nan0(x) for x in rho_f[k]])
                diff = C.paired_ci([a - b for a, b in zip(ori[k], ori[best_base])])
                net_sum['scores'][k] = {'tune_mean': mt[k], 'raw': raw, 'oriented_mean': float(np.mean(ori[k])),
                                        'diff_vs_best_base': diff, 'nan': nnan[k], 'per_seed_raw': rho_f[k]}
                tag = ' (grad)' if k in GRAD_SCORES + GRAD_SCORES_B else ' (base)'
                print(f'| {k}{tag} | {mt[k]:+.3f} | {fmt_ci(raw)} | {np.mean(ori[k]):+.3f} | '
                      f'{fmt_ci(diff) if k != best_base else "(reference)"} | {nnan[k]} |')
            d = C.paired_ci([a - b for a, b in zip(ori[best_grad], ori[best_base])])
            verdict = 'WORKS' if (d['mean'] >= 0.2 and d['lo'] > 0) else ('FAILS' if d['hi'] < 0.2 else 'UNCLEAR')
            net_sum['H3.1'] = {'diff': d, 'verdict': verdict}
            print(f'\n**H3.1 ({truth_name}, {net})**: primary {best_grad} vs {best_base}: {fmt_ci(d)} -> **{verdict}**\n')
            pooled_store.setdefault(truth_name, {})[net] = (ori[best_grad], ori[best_base])
            # H3.2: usefulness vs G, self and neighbours (raw sign, no orientation)
            print('H3.2 (raw Spearman, mean over final seeds [95% CI]; negative = owner direction, '
                  'high usefulness = MORE compressible):\n')
            print('| usefulness | self rho(U_l, G_l) | next rho(U_l, G_l+1) | prev rho(U_l, G_l-1) |')
            print('|---|---|---|---|')
            h32 = {}
            for u in ('U_va', 'U_tr', 'U_va_trap', 'U_va_late', 'U_va_b'):
                selfr = [nan0(sp(r['scores'][u], r['truth'][truth_name])) for r in fin]
                nxt = [nan0(sp(r['scores'][u][:-1], r['truth'][truth_name][1:])) for r in fin]
                prv = [nan0(sp(r['scores'][u][1:], r['truth'][truth_name][:-1])) for r in fin]
                cs, cn, cp = C.paired_ci(selfr), C.paired_ci(nxt), C.paired_ci(prv)

                def v32(c):
                    return 'owner-dir' if c['hi'] < 0 else ('opposite' if c['lo'] > 0 else 'unclear')
                h32[u] = {'self': cs, 'next': cn, 'prev': cp,
                          'verdict_self': v32(cs), 'verdict_next': v32(cn), 'verdict_prev': v32(cp)}
                print(f'| {u} | {fmt_ci(cs)} ({v32(cs)}) | {fmt_ci(cn)} ({v32(cn)}) | {fmt_ci(cp)} ({v32(cp)}) |')
            net_sum['H3.2'] = h32
            print()
            summary['nets'].setdefault(net, {})[truth_name] = net_sum
        # pooled across nets: per-seed mean of (oriented primary - oriented best baseline) across nets
        ps = pooled_store[truth_name]
        per_seed = [np.mean([ps[n][0][i] - ps[n][1][i] for n in ps]) for i in range(len(FINAL_SEEDS))]
        d = C.paired_ci(per_seed)
        verdict = 'WORKS' if (d['mean'] >= 0.2 and d['lo'] > 0) else ('FAILS' if d['hi'] < 0.2 else 'UNCLEAR')
        summary['pooled'][truth_name] = {'diff': d, 'verdict': verdict}
        print(f'**Pooled over nets ({truth_name})**: per-seed mean over nets of (primary - best baseline): '
              f'{fmt_ci(d)} -> {verdict}\n')
    if out_json:
        with open(out_json, 'w') as f:
            json.dump(summary, f, indent=1)
    return 0


def mode_smoke():
    for net in NETS:
        D = load_data(net, 100)
        m = build(net, D, 100)
        t0 = time.time()
        sc, info = train_scored(m, D, 0.03, 100, 100)
        t1 = time.time()
        sc.update(end_scores(m, D))
        base = baselines(m, D)
        tr, a, lo = truth(m, D)
        dl = info['val_loss_end'] - info['val_loss_start']
        print(net, f'train100 {t1 - t0:.2f}s total {time.time() - t0:.2f}s val {a:.3f} dL {dl:.4f} '
              f'sum trap_b {info["lca_va_trap_b_sum"]:.4f} sum left_b {info["lca_va_b_sum"]:.4f}')
        print('  lca_va', np.round(sc['lca_va'], 4).tolist(), 'gsnr', np.round(sc['gsnr'], 4).tolist())
        print('  taylor', np.round(sc['taylor'], 4).tolist(), 'fisher', np.round(sc['fisher'], 2).tolist())
        print('  base', {k: np.round(v, 2).tolist() for k, v in base.items()})
        print('  G', {k: np.round(v, 3).tolist() for k, v in tr.items() if k != 'ranks_used'}, tr['ranks_used'])
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 2:
        print(__doc__)
        return 2
    mode = argv[1]
    if mode == 'smoke':
        return mode_smoke()
    if mode == 'grid':
        nets = list(argv[2:]) or list(NETS)
        return mode_grid(nets)
    if mode == 'score':
        net = argv[2]
        which = argv[3]
        seeds = TUNE_SEEDS if which == 'tune' else FINAL_SEEDS if which == 'final' else \
            tuple(int(s) for s in which.split(','))
        return mode_score(net, seeds)
    if mode == 'analyze':
        return mode_analyze(argv[2] if argc > 2 else None)
    print('unknown mode', mode)
    return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
