"""Reviewer E8c round 1: independent rerun of a stratified sample of E8c nets, plus confound probes.

My own reimplementation (nothing from e8c_run.py / e8c_nulls.py is imported):
- training: my own SGD loop (common.MLP, torch.optim.SGD(momentum 0.9, weight_decay), common.Batches, the recipe of
  e6c_kfac.picked_recipes), traj30 moments recorded with retain_grad on the pre-activations (no module hooks), over
  steps t >= int(0.7 T); I also record the window means of h and d (for the centred-metric probe);
- final window: float64 copy of the net, per-example d_i = autograd of the SUM of per-example losses (torch's own
  loss functions, reduction='sum') with respect to the retained pre-activations;
- c_plain, c_KFAC (trace form; 4 deltas x 2 windows), E8a's sqrt_pair path, c_EF, c_TF (8 draws, the SPEC's
  generator seed 120000 + s, multinomial / bernoulli on the float32 predictive probabilities), c_TFx;
- gradcheck rows: d_i h_i^T against a single-example autograd gradient, and a central finite difference of one
  entry of W_l (float64);
- probe rows (reviewer's confound checks, not in the SPEC):
    kfac_centH   : traj30 / final, delta 0.01, S_h replaced by its covariance S_h - mu_h mu_h^T;
    kfac_centHG  : both S_h and S_g centred;
    kfac_meanH   : S_h replaced by mu_h mu_h^T only (rank one), S_g damped 0.01, no damping on the rank-one part;
    meanshare    : share of tr(S_g' V S_h' V^T) (0.01, traj30) carried by mu_h mu_h^T:
                   (V mu)^T S_g' (V mu) / tr(S_g' V S_h' V^T)   [S_h' damping excluded from the numerator];
    ef_centH     : c_EF with h_i - mu_h;
    kfac_perm*   : references built from W_0 itself, same entry distribution: rows permuted, columns permuted,
                   both, row signs flipped, column signs flipped (generator 7000 + s);
    kfac_trainedother : V = the trained W of the same layer of the net with seed s' = (s + 1) mod 10, same task and
                   decay (independent net); only for the nets where it was also rerun.

Usage (from verify/E8c_r1/):
  rerun.py nets <tag> <task:decay:seeds;...>   -> rerun_<tag>.jsonl
  rerun.py curve                                -> rerun_curve.jsonl (digits10 wd0.03 seed 0, every 10%)
  rerun.py nulls                                -> rerun_nulls.jsonl (null family k = 1..3 for 4 nets)
"""
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402
from e6c_kfac import picked_recipes, sqrt_pair  # noqa: E402  (frozen infrastructure; E8a's metric path)

DECAY = {'wd0': 0.0, 'wd0.001': 1e-3, 'wd0.01': 1e-2, 'wd0.03': 3e-2}
DELTAS = [0.0, 1e-3, 1e-2, 1e-1]
CHANCE = {'digits10': 0.1, 'planted': 0.5, 'global': 0.5}


class Out:
    def __init__(self, name):
        self.f = open(os.path.join(HERE, name), 'a', buffering=1)

    def write(self, **r):
        r.setdefault('t', time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.f.write(json.dumps(r) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


def aT(eta, lam, T, mu=0.9):
    a, b = 1.0, 0.0
    for _ in range(T):
        b = mu * b + lam * a
        a = a - eta * b
    return a


def forward_keep(m, x, keep):
    hs, zs = [], []
    nL = len(m.layers)
    for i, L in enumerate(m.layers):
        hs.append(x)
        z = L(x)
        if keep:
            z.retain_grad()
        zs.append(z)
        x = F.relu(z) if i < nL - 1 else z
    out = x.squeeze(-1) if x.shape[-1] == 1 else x
    return out, hs, zs


def train(D, lr, T, seed, wd, snap_every=None):
    m = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    nL = len(m.layers)
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    bat = C.Batches(len(D['Xtr']), 64, seed)
    start = int((1 - 0.3) * T)
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    mh = [torch.zeros(L.in_features, dtype=torch.float64) for L in m.layers]
    md = [torch.zeros(L.out_features, dtype=torch.float64) for L in m.layers]
    cnt = 0
    snaps = {0: [w.double().clone() for w in W0]} if snap_every else None
    m.train()
    for t in range(T):
        b = next(bat)
        opt.zero_grad(set_to_none=True)
        rec = t >= start
        out, hs, zs = forward_keep(m, D['Xtr'][b], rec)
        C.loss_fn(out, D['ytr'][b], D['n_out']).backward()
        opt.step()
        if rec:
            B = len(b)
            for i in range(nL):
                h = hs[i].detach().double()
                d = zs[i].grad.detach().double().reshape(B, -1) * B
                Sh[i] += h.T @ h
                Sg[i] += d.T @ d
                mh[i] += h.sum(0)
                md[i] += d.sum(0)
            cnt += B
        if snap_every and (t + 1) % snap_every == 0:
            snaps[t + 1] = [L.weight.detach().double().clone() for L in m.layers]
    Sh = [s / cnt for s in Sh]
    Sg = [s / cnt for s in Sg]
    mh = [s / cnt for s in mh]
    md = [s / cnt for s in md]
    return m, W0, Sh, Sg, mh, md, snaps


def dmp(S, delta):
    return S if delta == 0 else S + delta * torch.diagonal(S).mean() * torch.eye(len(S), dtype=S.dtype)


def kf(W, V, Sh, Sg, delta, damp_h=True):
    Shd = dmp(Sh, delta) if damp_h else Sh
    Sgd = dmp(Sg, delta)
    return float(torch.trace(Sgd @ W @ Shd @ V.T)), float(torch.trace(Sgd @ V @ Shd @ V.T))


def rat(n, d):
    return (n / d) if (np.isfinite(n) and np.isfinite(d) and d > 0) else None


def per_example(m, X, y_list, n_out):
    """Float64 copy; for each label vector in y_list, per-example d (list over layers) from autograd of the summed
    per-example loss w.r.t. the pre-activations. Returns (out, hs, [ds per label vector])."""
    m64 = C.MLP(m.layers[0].in_features, [64] * 5, n_out, seed=0)
    m64.load_state_dict(m.state_dict())
    m64 = m64.double()
    x = X.double()
    hs, zs = [], []
    nL = len(m64.layers)
    for i, L in enumerate(m64.layers):
        hs.append(x.detach())
        z = L(x)
        zs.append(z)
        x = F.relu(z) if i < nL - 1 else z
    logits = x
    res = []
    for y in y_list:
        if n_out == 1:
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), y.double(), reduction='sum')
        else:
            loss = F.cross_entropy(logits, y, reduction='sum')
        gs = torch.autograd.grad(loss, zs, retain_graph=True)
        res.append([g.detach() for g in gs])
    return logits.detach(), hs, res, m64


def loss64(o, y, n_out):
    """Per-example loss in float64 (common.loss_fn returns float32 for the binary tasks because of y.float())."""
    if n_out == 1:
        return F.binary_cross_entropy_with_logits(o, y.double())
    return F.cross_entropy(o, y)


def bil(Dl, Hl, W):
    return torch.einsum('ni,ij,nj->n', Dl, W, Hl)


def measure(task, did, s, D, m, W0, Sh, Sg, mh, md, out, extra_refs=None):
    n_out = D['n_out']
    lam = DECAY[did]
    eta, T, _ = picked_recipes()[task]
    base = dict(task=task, decay_id=did, seed=s, lam=lam, a_T=aT(eta, lam, T))
    va, _ = C.evaluate(m, D['Xva'], D['yva'], n_out)
    te, _ = C.evaluate(m, D['Xte'], D['yte'], n_out)
    tra, trl = C.evaluate(m, D['Xtr'], D['ytr'], n_out)
    out.write(**base, kind='net', val=va, test=te, train_acc=tra, train_loss=trl,
              collapsed=bool(tra < CHANCE[task] + 0.05))
    nL = len(m.layers)
    Ws = [L.weight.detach().double() for L in m.layers]
    W0d = [w.double() for w in W0]
    nul = C.MLP(D['d_in'], [64] * 5, n_out, seed=50000 + s)
    W0n = [L.weight.detach().double() for L in nul.layers]
    refs = {'W0': W0d, 'W0null': W0n}
    # final window, true labels + 8 draws + exact expectation
    N = len(D['Xtr'])
    with torch.no_grad():
        m64tmp = C.MLP(D['d_in'], [64] * 5, n_out, seed=0)
        m64tmp.load_state_dict(m.state_dict())
        lo = m64tmp.double()(D['Xtr'].double())
        prob = torch.sigmoid(lo) if n_out == 1 else torch.softmax(lo, -1)
    g = torch.Generator().manual_seed(120000 + s)
    draws = []
    for r in range(8):
        if n_out == 1:
            draws.append(torch.bernoulli(prob.float(), generator=g).long())
        else:
            draws.append(torch.multinomial(prob.float(), 1, replacement=True, generator=g).squeeze(-1))
    classes = [0, 1] if n_out == 1 else list(range(n_out))
    ylist = [D['ytr']] + draws + [torch.full((N,), k, dtype=torch.long) for k in classes]
    logits, hs, dsl, m64 = per_example(m, D['Xtr'], ylist, n_out)
    d_true, d_draw, d_cls = dsl[0], dsl[1:9], dsl[9:]
    agree = [float((y == D['ytr']).double().mean()) for y in draws]
    out.write(**base, kind='tf_draws', share_equal_true=agree,
              mean_p_true=float((prob if n_out > 1 else torch.stack([1 - prob, prob], -1))[torch.arange(N), D['ytr']].mean()))
    Sh_f = [h.T @ h / N for h in hs]
    Sg_f = [d.T @ d / N for d in d_true]
    mh_f = [h.mean(0) for h in hs]
    md_f = [d.mean(0) for d in d_true]
    wts = [(1 - prob) if k == 0 else prob for k in classes] if n_out == 1 else [prob[:, k] for k in classes]
    with torch.no_grad():
        for l in range(nL):
            W = Ws[l]
            allrefs = dict(refs)
            if 1 <= l <= nL - 2:
                gp = torch.Generator().manual_seed(7000 + s)
                pr = torch.randperm(64, generator=gp)
                pc = torch.randperm(64, generator=gp)
                sr = (torch.randint(0, 2, (64,), generator=gp) * 2 - 1).double()
                sc = (torch.randint(0, 2, (64,), generator=gp) * 2 - 1).double()
                allrefs.update(W0_permrows=W0d[l][pr], W0_permcols=W0d[l][:, pc],
                               W0_permboth=W0d[l][pr][:, pc], W0_signrows=sr[:, None] * W0d[l],
                               W0_signcols=W0d[l] * sc[None, :])
                if extra_refs is not None and l in extra_refs:
                    allrefs['W_trainedother'] = extra_refs[l]
            for ref, Vs in allrefs.items():
                V = Vs if ref.startswith('W0_') or ref == 'W_trainedother' else Vs[l]
                core = ref in refs

                def add(metric, delta, window, num, den, **kw):
                    out.write(**base, kind='c' if core and metric in ('plain', 'kfac', 'kfac_e8apath', 'ef', 'tf',
                                                                      'tf_exact') else 'probe',
                              layer=l, metric=metric, reference=ref, delta=delta, window=window, num=num, den=den,
                              value=rat(num, den), **kw)
                add('plain', None, None, float((W * V).sum()), float((V * V).sum()))
                for window, (A_, B_) in (('traj30', (Sh[l], Sg[l])), ('final', (Sh_f[l], Sg_f[l]))):
                    for delta in (DELTAS if core else [0.01]):
                        add('kfac', delta, window, *kf(W, V, A_, B_, delta))
                if not core and not (1 <= l <= nL - 2):
                    continue
                if core:
                    A, _ = sqrt_pair(Sh[l])
                    B, _ = sqrt_pair(Sg[l])
                    K0, KW = B @ V @ A, B @ W @ A
                    den = float((K0 * K0).sum())
                    num = float((KW * K0).sum())
                    out.write(**base, kind='c', layer=l, metric='kfac_e8apath', reference=ref, delta=0.01,
                              window='traj30', num=num, den=den,
                              value=(float(np.float32(num / den)) if den > 0 else None))
                    bw, bv = bil(d_true[l], hs[l], W), bil(d_true[l], hs[l], V)
                    add('ef', None, 'final', float((bw * bv).sum()), float((bv * bv).sum()))
                    nt = dt = 0.0
                    for dd in d_draw:
                        bw, bv = bil(dd[l], hs[l], W), bil(dd[l], hs[l], V)
                        nt += float((bw * bv).sum())
                        dt += float((bv * bv).sum())
                    add('tf', None, 'final', nt, dt)
                    nt = dt = 0.0
                    for dd, wk in zip(d_cls, wts):
                        bw, bv = bil(dd[l], hs[l], W), bil(dd[l], hs[l], V)
                        nt += float((wk * bw * bv).sum())
                        dt += float((wk * bv * bv).sum())
                    add('tf_exact', None, 'final', nt, dt)
                # probes (hidden layers; all references)
                if 1 <= l <= nL - 2:
                    for window, (A_, B_, mu_h, mu_d) in (('traj30', (Sh[l], Sg[l], mh[l], md[l])),
                                                          ('final', (Sh_f[l], Sg_f[l], mh_f[l], md_f[l]))):
                        Shc = A_ - torch.outer(mu_h, mu_h)
                        Sgc = B_ - torch.outer(mu_d, mu_d)
                        add('kfac_centH', 0.01, window, *kf(W, V, Shc, B_, 0.01))
                        add('kfac_centHG', 0.01, window, *kf(W, V, Shc, Sgc, 0.01))
                        Sgd = dmp(B_, 0.01)
                        wm, vm = W @ mu_h, V @ mu_h
                        add('kfac_meanH', 0.01, window, float(wm @ Sgd @ vm), float(vm @ Sgd @ vm))
                        _, full = kf(V, V, A_, B_, 0.01)
                        add('meanshare', 0.01, window, float(vm @ Sgd @ vm), full)
                        # how much of the numerator / denominator is the centred part
                        add('h_mean_energy', None, window, float(mu_h @ mu_h), float(torch.trace(A_)))
                    hc = hs[l] - mh_f[l][None]
                    bw, bv = bil(d_true[l], hc, W), bil(d_true[l], hc, V)
                    add('ef_centH', None, 'final', float((bw * bv).sum()), float((bv * bv).sum()))
    # gradcheck: one hidden layer, 3 examples, single-example autograd and a central finite difference
    # (step chosen so the predicted loss change is about 1e-7 x max(loss, 1e-3); skipped if that step would exceed
    # 1e-2 x max |W_l| or the change is below 1e-12 relative to the loss: float64 cannot resolve it)
    l = 2
    worst_ag, worst_fd, fd_done, fd_skip = 0.0, 0.0, 0, 0
    fd_pairs = []
    for i in (0, N // 2, N - 1):
        m1 = C.MLP(D['d_in'], [64] * 5, n_out, seed=0)
        m1.load_state_dict(m.state_dict())
        m1 = m1.double()
        o = m1(D['Xtr'][i:i + 1].double())
        li = C.loss_fn(o, D['ytr'][i:i + 1], n_out)
        li.backward()
        G = m1.layers[l].weight.grad.detach()
        Gm = torch.outer(d_true[l][i], hs[l][i])
        sc = max(float(G.abs().max()), 1e-300)
        worst_ag = max(worst_ag, float((G - Gm).abs().max()) / sc)
        a, b_ = np.unravel_index(int(G.abs().argmax()), G.shape)
        g_ab = float(Gm[a, b_])
        L0 = float(loss64(o.detach(), D['ytr'][i:i + 1], n_out))
        wmax = float(m1.layers[l].weight.detach().abs().max())
        eps = 1e-7 * max(L0, 1e-3) / max(abs(g_ab), 1e-300)
        if eps > 1e-2 * wmax or abs(g_ab) * eps < 1e-12 * max(L0, 1e-300):
            fd_skip += 1
            continue
        with torch.no_grad():
            w = m1.layers[l].weight
            w0 = float(w[a, b_])
            w[a, b_] = w0 + eps
            lp = float(loss64(m1(D['Xtr'][i:i + 1].double()), D['ytr'][i:i + 1], n_out))
            w[a, b_] = w0 - eps
            lm = float(loss64(m1(D['Xtr'][i:i + 1].double()), D['ytr'][i:i + 1], n_out))
            w[a, b_] = w0
        fd = (lp - lm) / (2 * eps)
        fd_done += 1
        fd_pairs.append((g_ab, fd))
        worst_fd = max(worst_fd, abs(fd - g_ab) / abs(g_ab))
    out.write(**base, kind='gradcheck', layer=l, worst_rel_autograd=worst_ag, worst_rel_fd=(worst_fd if fd_done else None),
              fd_done=fd_done, fd_skipped=fd_skip, fd_pairs=fd_pairs)
    return Ws


def cmd_nets(tag, spec):
    out = Out(f'rerun_{tag}.jsonl')
    n_err = 0
    for part in spec.split(';'):
        task, did, seeds = part.split(':')
        seeds = [int(x) for x in seeds.split(',')]
        eta, T, _ = picked_recipes()[task]
        trained = {}
        for s in seeds:
            t0 = time.time()
            try:
                D = C.TASKS[task](s)
                m, W0, Sh, Sg, mh, md, _ = train(D, eta, T, s, DECAY[did])
                trained[s] = (D, m, W0, Sh, Sg, mh, md)
            except Exception as e:
                n_err += 1
                out.write(kind='net', task=task, decay_id=did, seed=s, error=repr(e), tb=traceback.format_exc())
                print('ERROR', task, did, s, repr(e), flush=True)
        for s, (D, m, W0, Sh, Sg, mh, md) in trained.items():
            other = (s + 1) % 10
            extra = None
            if other in trained:
                extra = {l: trained[other][1].layers[l].weight.detach().double() for l in (1, 2, 3, 4)}
            try:
                measure(task, did, s, D, m, W0, Sh, Sg, mh, md, out, extra)
                print(task, did, s, 'done', flush=True)
            except Exception as e:
                n_err += 1
                out.write(kind='net', task=task, decay_id=did, seed=s, error=repr(e), tb=traceback.format_exc())
                print('ERROR', task, did, s, repr(e), flush=True)
    print('errors', n_err, flush=True)
    return n_err


def cmd_curve():
    out = Out('rerun_curve.jsonl')
    task, did, s = 'digits10', 'wd0.03', 0
    eta, T, _ = picked_recipes()[task]
    D = C.TASKS[task](s)
    m, W0, Sh, Sg, mh, md, snaps = train(D, eta, T, s, DECAY[did], snap_every=T // 10)
    nul = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=50000 + s)
    W0n = [L.weight.detach().double() for L in nul.layers]
    W0d = [w.double() for w in W0]
    for st in sorted(snaps):
        for l in range(6):
            for ref, V in (('W0', W0d[l]), ('W0null', W0n[l])):
                Wt = snaps[st][l]
                out.write(kind='curve', task=task, decay_id=did, seed=s, step=st, a_t=aT(eta, 3e-2, st), layer=l,
                          reference=ref, c_plain=rat(float((Wt * V).sum()), float((V * V).sum())),
                          c_kfac=rat(*kf(Wt, V, Sh[l], Sg[l], 0.01)))
    print('curve done', flush=True)
    return 0


def cmd_nulls():
    """Null family k = 1..3 (seed 50000 + 1000 k + s) for 4 nets, K-FAC traj30 0.01 and plain."""
    out = Out('rerun_nulls.jsonl')
    for task, did, s in (('digits10', 'wd0.03', 4), ('planted', 'wd0.03', 0), ('planted', 'wd0.01', 3),
                         ('global', 'wd0.001', 5)):
        eta, T, _ = picked_recipes()[task]
        D = C.TASKS[task](s)
        m, W0, Sh, Sg, mh, md, _ = train(D, eta, T, s, DECAY[did])
        for k in (1, 2, 3):
            nul = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=50000 + 1000 * k + s)
            for l in (1, 2, 3, 4):
                W = m.layers[l].weight.detach().double()
                V = nul.layers[l].weight.detach().double()
                out.write(kind='cnull', task=task, decay_id=did, seed=s, k=k, layer=l,
                          kfac=rat(*kf(W, V, Sh[l], Sg[l], 0.01)), plain=rat(float((W * V).sum()), float((V * V).sum())))
        print('nulls', task, did, s, flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cmd = argv[1]
    if cmd == 'nets':
        rc = 1 if cmd_nets(argv[2], argv[3]) else 0
    elif cmd == 'curve':
        rc = cmd_curve()
    elif cmd == 'nulls':
        rc = cmd_nulls()
    else:
        raise SystemExit('unknown command')
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
