"""E8c review round 2: independent reimplementation of E8c's measurements, plus checks and confound probes.

Own code for everything except the frozen project primitives (common.MLP for the He-uniform init, common.Batches for
the minibatch order, common.TASKS for the data, common.paired_ci) and torch's own samplers (the SPEC fixes the
generator seed of the c_TF label draws, so the same torch sampler call must be used for the draws to be the same).
Nothing is imported from the builder's e8c_*.py, e7a_sweep.py or e8a_run.py.

Per net:
  - my own SGD loop (momentum 0.9, coupled weight decay, written out by hand), my own traj30 moments from
    retain_grad on the pre-activations (not module hooks), over steps s >= int(0.7 T);
  - final-window quantities in float64 with hand-written backprop (no autograd): d_l = (d_{l+1} W_{l+1}) * 1[z_l > 0];
  - c_plain; c_KFAC by the trace form with a different association, sum((S_g W) * (V S_h)); c_KFAC by the
    square-root form (eigh) at delta > 0; c_EF, c_TF (8 draws, generator 120000 + s), c_TFx; E8a's fp32 c_l;
  - checks: per-example gradient of one hidden layer against autograd on a float64 single-example loss, and central
    finite differences;
  - probes (HE12 metric, traj30 moments, delta 0.01, hidden layers, decay as given):
      P1 metric concentration: in the eigenbases of the damped S_g (mu_i, u_i) and S_h (lam_j, v_j), with weights
         w_ij = mu_i lam_j, c restricted to the K heaviest pairs and to the rest, K = 1, 4, 16, 64, 256 of 4096;
         share of den(W0) in the top K pairs; same for W0';
      P2 S_h centred (mean activation removed), and S_h and S_g centred;
      P3 bias included in the K-FAC metric (augmented input [h; 1], W_aug = [W b], V_aug = [V 0]);
      P4 c_EF after dropping the top 1% and 10% of examples by (d_i^T W0 h_i)^2; effective number of examples;
      P5 metric cosines cos_M(W, W0), cos_M(W, W0') and the metric norm ratio |W|_M / |W0|_M.

Usage (from this folder): rerun_indep.py run [stratified|all|t:d:s,...]  -> rerun_indep.jsonl
                          rerun_indep.py compare
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PG, 'code'))
import common as C  # noqa: E402

TASKS = ['digits10', 'planted', 'global']
DEC = ['wd0', 'wd0.001', 'wd0.01', 'wd0.03']
DELTAS = [0.0, 1e-3, 1e-2, 1e-1]
HID = (1, 2, 3, 4)
OUT = os.path.join(HERE, 'rerun_indep.jsonl')


def rd(name):
    with open(os.path.join(PG, 'results', name + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


def recipes():
    """lr, steps, lambda and a_T of every (task, decay) cell, read from the builder's own net rows (configuration
    only; the E8a recipes)."""
    out = {}
    for name in ('e8c_nets_a', 'e8c_nets_b'):
        for r in rd(name):
            if r['kind'] == 'net':
                out[(r['task'], r['decay_id'])] = (r['lr'], r['steps'], r['lam'], r['a_T'])
    return out


def a_T_mine(eta, mu, lam, T):
    """Coefficient of W0 in W_T under SGD(momentum mu, coupled decay lam): v <- mu v + lam a; a <- a - eta v."""
    a, v = 1.0, 0.0
    for _ in range(T):
        v = mu * v + lam * a
        a = a - eta * v
    return a


# ----------------------------------------------------------------------------- training (own loop)

def train(D, eta, T, s, lam):
    m = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=s)
    W0 = [L.weight.detach().clone() for L in m.layers]
    params = list(m.parameters())
    bufs = [None] * len(params)
    nL = len(m.layers)
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    mh = [torch.zeros(L.in_features, dtype=torch.float64) for L in m.layers]
    mg = [torch.zeros(L.out_features, dtype=torch.float64) for L in m.layers]
    cnt = 0
    start = int((1 - 0.3) * T)
    batches = C.Batches(len(D['Xtr']), 64, s)
    X, y, n_out = D['Xtr'], D['ytr'], D['n_out']
    m.train()
    for step in range(T):
        b = next(batches)
        rec = step >= start
        x = X[b]
        hs, zs = [], []
        for i, L in enumerate(m.layers):
            hs.append(x)
            z = L(x)
            if rec:
                z.retain_grad()
            zs.append(z)
            x = F.relu(z) if i < nL - 1 else z
        out = x.squeeze(-1) if x.shape[-1] == 1 else x
        loss = F.binary_cross_entropy_with_logits(out, y[b].float()) if n_out == 1 else F.cross_entropy(out, y[b])
        for p in params:
            p.grad = None
        loss.backward()
        with torch.no_grad():
            for i, p in enumerate(params):
                g = p.grad.add(p, alpha=lam) if lam != 0 else p.grad
                if bufs[i] is None:
                    bufs[i] = g.detach().clone()
                else:
                    bufs[i].mul_(0.9).add_(g, alpha=1)
                p.add_(bufs[i], alpha=-eta)
            if rec:
                B = len(b)
                for i in range(nL):
                    h = hs[i].detach().double()
                    d = zs[i].grad.detach().double().reshape(B, -1) * B
                    Sh[i] += h.T @ h
                    Sg[i] += d.T @ d
                    mh[i] += h.sum(0)
                    mg[i] += d.sum(0)
                cnt += B
    Sh = [S / cnt for S in Sh]
    Sg = [S / cnt for S in Sg]
    mh = [v / cnt for v in mh]
    mg = [v / cnt for v in mg]
    return m, W0, Sh, Sg, mh, mg


@torch.no_grad()
def accuracy(m, X, y, n_out):
    out = m(X)
    pred = (out > 0).long() if n_out == 1 else out.argmax(-1)
    return float((pred == y).float().mean())


# ----------------------------------------------------------------------------- float64 forward / hand backprop

def fwd64(Ws, bs, X):
    hs, zs = [], []
    x = X.double()
    for l, (W, b) in enumerate(zip(Ws, bs)):
        hs.append(x)
        z = x @ W.T + b
        zs.append(z)
        x = torch.relu(z) if l < len(Ws) - 1 else z
    return x, hs, zs


def backprop(Ws, zs, e):
    """d_l for every layer given the output gradient e (N x n_out)."""
    ds = [None] * len(Ws)
    d = e
    for l in range(len(Ws) - 1, -1, -1):
        ds[l] = d
        if l > 0:
            d = (d @ Ws[l]) * (zs[l - 1] > 0).double()
    return ds


def out_grad(out, y, n_out):
    if n_out == 1:  # out is (N,) after the squeeze
        return (torch.sigmoid(out) - y.double()).reshape(-1, 1)
    p = torch.softmax(out, -1)
    return p - F.one_hot(y, n_out).double()


def bil(d, h, M):
    """d_i^T M h_i for every i (association: (h M^T) * d)."""
    return ((h @ M.T) * d).sum(1)


def damp(S, delta):
    return S + delta * torch.diagonal(S).mean() * torch.eye(len(S), dtype=S.dtype) if delta else S.clone()


def kfac_trace2(W, V, Sh, Sg, delta):
    Shd, Sgd = damp(Sh, delta), damp(Sg, delta)
    num = float(((Sgd @ W) * (V @ Shd)).sum())
    den = float(((Sgd @ V) * (V @ Shd)).sum())
    return num, den


def psd_sqrt(S):
    e, U = torch.linalg.eigh(S)
    return (U * e.clamp_min(0).sqrt()) @ U.T


def kfac_sqrt(W, V, Sh, Sg, delta):
    A, B = psd_sqrt(damp(Sh, delta)), psd_sqrt(damp(Sg, delta))
    KV = B @ V @ A
    return float(((B @ W @ A) * KV).sum()), float((KV * KV).sum())


def e8a_c(W, V, Sh, Sg):
    def sq(S):
        S = S + 0.01 * torch.diagonal(S).mean() * torch.eye(len(S), dtype=S.dtype)
        e, U = torch.linalg.eigh(S)
        return (U * e.clamp_min(1e-12).sqrt()) @ U.T
    A, B = sq(Sh), sq(Sg)
    K0 = B @ V @ A
    den = float((K0 * K0).sum())
    return float(np.float32(float(((B @ W @ A) * K0).sum()) / den)) if den > 0 else 0.0


def ratio(num, den):
    if not (math.isfinite(num) and math.isfinite(den)) or den <= 0:
        return None
    return num / den


# ----------------------------------------------------------------------------- one net

def one_net(t, d, s, cfg):
    eta, T, lam, a_T_rec = cfg
    D = C.TASKS[t](s)
    n_out = D['n_out']
    t0 = time.time()
    m, W0, Sh, Sg, mh, mg = train(D, eta, T, s, lam)
    train_s = time.time() - t0
    base = dict(task=t, decay_id=d, seed=s, lam=lam, lr=eta, steps=T)
    net = dict(base, kind='net', test=accuracy(m, D['Xte'], D['yte'], n_out),
               val=accuracy(m, D['Xva'], D['yva'], n_out), train_acc=accuracy(m, D['Xtr'], D['ytr'], n_out),
               a_T_mine=a_T_mine(eta, 0.9, lam, T), a_T_rec=a_T_rec, train_s=round(train_s, 2))
    rows = [net]
    Ws = [L.weight.detach().double() for L in m.layers]
    bs = [L.bias.detach().double() for L in m.layers]
    W0d = [w.double() for w in W0]
    nul = C.MLP(D['d_in'], [64] * 5, n_out, seed=50000 + s)
    W0n = [L.weight.detach().double() for L in nul.layers]
    refs = {'W0': W0d, 'W0null': W0n}
    nL = len(Ws)
    with torch.no_grad():
        out, hs, zs = fwd64(Ws, bs, D['Xtr'])
        if n_out == 1:
            out = out.squeeze(-1)
        N = len(D['Xtr'])
        ds_true = backprop(Ws, zs, out_grad(out, D['ytr'], n_out))
        Shf = [h.T @ h / N for h in hs]
        Sgf = [g.T @ g / N for g in ds_true]
        prob = torch.sigmoid(out) if n_out == 1 else torch.softmax(out, -1)
        gen = torch.Generator().manual_seed(120000 + s)
        tf = {(l, r): [0.0, 0.0] for l in range(nL) for r in refs}
        agree_true = []
        for _ in range(8):
            ys = torch.bernoulli(prob.float(), generator=gen).long() if n_out == 1 else \
                torch.multinomial(prob.float(), 1, replacement=True, generator=gen).squeeze(-1)
            agree_true.append(float((ys == D['ytr']).double().mean()))
            dd = backprop(Ws, zs, out_grad(out, ys, n_out))
            for l in range(nL):
                bw = bil(dd[l], hs[l], Ws[l])
                for r, Vs in refs.items():
                    bv = bil(dd[l], hs[l], Vs[l])
                    tf[(l, r)][0] += float((bw * bv).sum())
                    tf[(l, r)][1] += float((bv * bv).sum())
        if n_out == 1:
            ptrue = torch.where(D['ytr'] == 1, prob, 1 - prob)
        else:
            ptrue = prob.gather(1, D['ytr'][:, None]).squeeze(1)
        net.update(tf_draw_agree=float(np.mean(agree_true)), mean_p_true=float(ptrue.mean()))
        tfx = {(l, r): [0.0, 0.0] for l in range(nL) for r in refs}
        classes = [0, 1] if n_out == 1 else list(range(n_out))
        for k in classes:
            yk = torch.full((N,), k, dtype=torch.long)
            wk = (prob if k == 1 else 1 - prob) if n_out == 1 else prob[:, k]
            dd = backprop(Ws, zs, out_grad(out, yk, n_out))
            for l in range(nL):
                bw = bil(dd[l], hs[l], Ws[l])
                for r, Vs in refs.items():
                    bv = bil(dd[l], hs[l], Vs[l])
                    tfx[(l, r)][0] += float((wk * bw * bv).sum())
                    tfx[(l, r)][1] += float((wk * bv * bv).sum())

        def add(l, metric, r, delta, window, num, den, **extra):
            rows.append(dict(base, kind='c', layer=l, metric=metric, reference=r, delta=delta, window=window,
                             value=ratio(num, den), num=num, den=den, **extra))
        for l in range(nL):
            W = Ws[l]
            for r, Vs in refs.items():
                V = Vs[l]
                add(l, 'plain', r, None, None, float((W * V).sum()), float((V * V).sum()))
                for window, (A_, B_) in (('traj30', (Sh[l], Sg[l])), ('final', (Shf[l], Sgf[l]))):
                    for delta in DELTAS:
                        add(l, 'kfac', r, delta, window, *kfac_trace2(W, V, A_, B_, delta))
                        if delta > 0:
                            add(l, 'kfac_sqrt', r, delta, window, *kfac_sqrt(W, V, A_, B_, delta))
                rows.append(dict(base, kind='c', layer=l, metric='kfac_e8apath', reference=r, delta=0.01,
                                 window='traj30', value=e8a_c(W, V, Sh[l], Sg[l])))
                bw, bv = bil(ds_true[l], hs[l], W), bil(ds_true[l], hs[l], V)
                add(l, 'ef', r, None, 'final', float((bw * bv).sum()), float((bv * bv).sum()))
                add(l, 'tf', r, None, 'final', *tf[(l, r)])
                add(l, 'tf_exact', r, None, 'final', *tfx[(l, r)])

    # ------------------------------------------------------------- per-example gradient check (layer 2)
    chk = per_example_check(Ws, bs, D, ds_true, hs, n_out)
    net.update(chk)

    # ------------------------------------------------------------- probes (HE12 metric: traj30, delta 0.01)
    with torch.no_grad():
        for l in HID:
            W = Ws[l]
            pr = dict(base, kind='probe', layer=l)
            Shd, Sgd = damp(Sh[l], 0.01), damp(Sg[l], 0.01)
            lam_h, Vh = torch.linalg.eigh(Shd)
            mu_g, Ug = torch.linalg.eigh(Sgd)
            w = mu_g[:, None] * lam_h[None, :]
            order = torch.argsort(w.flatten(), descending=True)
            MW = Ug.T @ W @ Vh
            normW = float((w * MW * MW).sum())
            for r, Vs in refs.items():
                M = Ug.T @ Vs[l] @ Vh
                tden = (w * M * M).flatten()[order]
                tnum = (w * MW * M).flatten()[order]
                den = float(tden.sum())
                pr[f'P1_{r}_c_all'] = ratio(float(tnum.sum()), den)
                for K in (1, 4, 16, 64, 256):
                    pr[f'P1_{r}_share_top{K}'] = float(tden[:K].sum()) / den if den > 0 else None
                    pr[f'P1_{r}_c_top{K}'] = ratio(float(tnum[:K].sum()), float(tden[:K].sum()))
                    pr[f'P1_{r}_c_rest{K}'] = ratio(float(tnum[K:].sum()), float(tden[K:].sum()))
                pr[f'P1_{r}_neff_pairs'] = float(tden.sum() ** 2 / (tden ** 2).sum()) if den > 0 else None
                # P5 metric cosine and norms
                # sqrt(den) * sqrt(normW), not sqrt(den * normW): the product underflows to 0 in collapsed nets
                pr[f'P5_{r}_cos'] = ratio(float(tnum.sum()), math.sqrt(den) * math.sqrt(normW)) \
                    if den > 0 and normW > 0 else None
                pr[f'P5_{r}_normratio'] = math.sqrt(normW / den) if den > 0 else None
                # P2 centred S_h; S_h and S_g centred
                Shc = Sh[l] - torch.outer(mh[l], mh[l])
                Sgc = Sg[l] - torch.outer(mg[l], mg[l])
                pr[f'P2_{r}_c_hcentred'] = ratio(*kfac_trace2(W, Vs[l], Shc, Sg[l], 0.01))
                pr[f'P2_{r}_c_bothcentred'] = ratio(*kfac_trace2(W, Vs[l], Shc, Sgc, 0.01))
                pr[f'P2_{r}_c_meanonly'] = ratio(*kfac_trace2(W, Vs[l], torch.outer(mh[l], mh[l]), Sg[l], 0.01))
                # P3 bias in the metric
                n_in = Sh[l].shape[0]
                Sa = torch.zeros(n_in + 1, n_in + 1, dtype=torch.float64)
                Sa[:n_in, :n_in] = Sh[l]
                Sa[:n_in, n_in] = mh[l]
                Sa[n_in, :n_in] = mh[l]
                Sa[n_in, n_in] = 1.0
                Wa = torch.cat([W, bs[l][:, None]], 1)
                Va = torch.cat([Vs[l], torch.zeros(Vs[l].shape[0], 1, dtype=torch.float64)], 1)
                pr[f'P3_{r}_c_bias'] = ratio(*kfac_trace2(Wa, Va, Sa, Sg[l], 0.01))
                # P4 drop the heaviest examples from c_EF
                bw, bv = bil(ds_true[l], hs[l], W), bil(ds_true[l], hs[l], Vs[l])
                q = bv * bv
                o = torch.argsort(bil(ds_true[l], hs[l], W0d[l]) ** 2, descending=True)  # ranked by W0's terms
                for frac in (0.0, 0.01, 0.1):
                    keep = o[int(round(frac * N)):]
                    pr[f'P4_{r}_ef_drop{frac:g}'] = ratio(float((bw[keep] * bv[keep]).sum()), float(q[keep].sum()))
                pr[f'P4_{r}_neff_examples'] = float(q.sum() ** 2 / (q * q).sum()) if float(q.sum()) > 0 else None
            rows.append(pr)
    net['total_s'] = round(time.time() - t0, 2)
    return rows


def per_example_check(Ws, bs, D, ds_true, hs, n_out, layer=2, idx=(0, 1, 2)):
    """d_i h_i^T against autograd of the float64 single-example loss; central finite differences on 3 entries."""
    worst_ag, worst_fd, n_fd = 0.0, 0.0, 0

    def loss_i(Wl, i):
        x = D['Xtr'][i:i + 1].double()
        for l in range(len(Ws)):
            W = Wl if l == layer else Ws[l]
            x = x @ W.T + bs[l]
            if l < len(Ws) - 1:
                x = torch.relu(x)
        o = x.squeeze(-1)
        y = D['ytr'][i:i + 1]
        if n_out == 1:
            return (F.softplus(o) - y.double() * o).sum()  # float64 BCE with logits
        return -torch.log_softmax(x, -1)[0, y[0]]

    for i in idx:
        G = torch.outer(ds_true[layer][i], hs[layer][i])
        Wl = Ws[layer].clone().requires_grad_(True)
        L = loss_i(Wl, i)
        g, = torch.autograd.grad(L, Wl)
        scale = max(float(g.abs().max()), 1e-300)
        worst_ag = max(worst_ag, float((G - g).abs().max()) / scale)
        # finite differences on the three entries with the largest |G|
        flat = torch.argsort(G.abs().flatten(), descending=True)[:3]
        for f in flat:
            j, k = divmod(int(f), G.shape[1])
            eps = 1e-6
            with torch.no_grad():
                Wp, Wm = Ws[layer].clone(), Ws[layer].clone()
                Wp[j, k] += eps
                Wm[j, k] -= eps
                fd = (float(loss_i(Wp, i)) - float(loss_i(Wm, i))) / (2 * eps)
            if abs(float(G[j, k])) > 1e-8:
                n_fd += 1
                worst_fd = max(worst_fd, abs(fd - float(G[j, k])) / abs(float(G[j, k])))
    return dict(chk_autograd_rel=worst_ag, chk_fd_rel=worst_fd, chk_fd_n=n_fd)


# ----------------------------------------------------------------------------- drivers

def job_list(which):
    if which.startswith('list:'):
        out = []
        for x in which[5:].split(','):
            t, d, s = x.split(':')
            out.append((t, d, int(s)))
        return out
    out = []
    for t in TASKS:
        for d in DEC:
            if which == 'all' or (t, d) in (('digits10', 'wd0.03'), ('planted', 'wd0.03')):
                seeds = range(10)
            else:
                seeds = (3, 7)
            out += [(t, d, s) for s in seeds]
    if which != 'all':
        out.append(('global', 'wd0.01', 0))  # a collapsed net outside wd0.03
    return out


def cmd_run(which):
    cfg = recipes()
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l)
            if r['kind'] == 'net':
                done.add((r['task'], r['decay_id'], r['seed']))
    code = C.code_identity(os.path.abspath(__file__))
    n_err = 0
    with open(OUT, 'a', buffering=1) as f:
        for t, d, s in job_list(which):
            if (t, d, s) in done:
                continue
            try:
                rows = one_net(t, d, s, cfg[(t, d)])
            except Exception as e:
                n_err += 1
                rows = [dict(kind='net', task=t, decay_id=d, seed=s, error=repr(e), tb=traceback.format_exc())]
            for r in rows:
                r.setdefault('code', code)
                f.write(json.dumps(r) + '\n')
            f.flush()
            os.fsync(f.fileno())
            print('net', t, d, s, rows[0].get('error', ''), rows[0].get('total_s'), flush=True)
    print('errors', n_err)
    return n_err


def cmd_compare():
    mine = [json.loads(l) for l in open(OUT) if l.strip()]
    theirs = rd('e8c_nets_a') + rd('e8c_nets_b')
    tn = {(r['task'], r['decay_id'], r['seed']): r for r in theirs if r['kind'] == 'net'}
    tc = {(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'], r['window']): r
          for r in theirs if r['kind'] == 'c'}
    e8a = {}
    for name in ('e8a_sgd_a', 'e8a_sgd_b'):
        for r in rd(name):
            if r['kind'] == 'net' and 'error' not in r:
                e8a[(r['task'], r['decay_id'], r['seed'])] = r
    nets = [r for r in mine if r['kind'] == 'net']
    print('nets', len(nets), 'errors', sum('error' in r for r in nets))
    ok_net = 0
    for r in nets:
        o = tn[(r['task'], r['decay_id'], r['seed'])]
        same = all(r[f] == o[f] for f in ('test', 'val', 'train_acc')) and r['a_T_mine'] == o['a_T']
        ok_net += same
        if not same:
            print('  net differs', r['task'], r['decay_id'], r['seed'], {f: (r[f], o[f]) for f in
                                                                        ('test', 'val', 'train_acc')},
                  r['a_T_mine'], o['a_T'])
    print(f'net rows (test, val, train acc, a_T) bit-equal: {ok_net}/{len(nets)}')
    by = {}
    n_def_mismatch = 0
    e8a_eq, e8a_n = 0, 0
    for r in mine:
        if r['kind'] != 'c':
            continue
        if r['metric'] == 'kfac_e8apath':
            if r['reference'] == 'W0':
                e8a_n += 1
                e8a_eq += r['value'] == e8a[(r['task'], r['decay_id'], r['seed'])]['c'][r['layer']]
            o = tc[(r['task'], r['decay_id'], r['seed'], r['layer'], 'kfac_e8apath', r['reference'], 0.01, 'traj30')]
            key = 'kfac_e8apath'
        elif r['metric'] == 'kfac_sqrt':
            o = tc[(r['task'], r['decay_id'], r['seed'], r['layer'], 'kfac', r['reference'], r['delta'], r['window'])]
            key = f'kfac_sqrt vs builder trace, delta {r["delta"]:g}'
        else:
            o = tc[(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'],
                    r['window'])]
            key = r['metric'] + ('' if r['metric'] != 'kfac' else f' {r["window"]} {r["delta"]:g}')
        a, b = r['value'], o['value']
        st = by.setdefault(key, dict(n=0, eq=0, worst_rel=0.0, worst_abs=0.0, both_undef=0))
        if (a is None) != (b is None):
            n_def_mismatch += 1
            if n_def_mismatch <= 10:
                print('  defined/undefined differs', key, r['task'], r['decay_id'], r['seed'], r['layer'],
                      r['reference'], a, b, r.get('den'), o.get('den'))
            continue
        if a is None:
            st['both_undef'] += 1
            continue
        st['n'] += 1
        st['eq'] += a == b
        st['worst_abs'] = max(st['worst_abs'], abs(a - b))
        st['worst_rel'] = max(st['worst_rel'], abs(a - b) / max(abs(b), 1e-300))
    for k in sorted(by):
        v = by[k]
        print(f'  {k:40s} n {v["n"]:5d} bit-equal {v["eq"]:5d} worst rel {v["worst_rel"]:.2e} worst abs '
              f'{v["worst_abs"]:.2e} both undefined {v["both_undef"]}')
    print('defined/undefined disagreements', n_def_mismatch)
    print(f'E8a recorded c_l reproduced bit for bit by my own E8a-formula code: {e8a_eq}/{e8a_n}')
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argv[1] == 'run':
        rc = 1 if cmd_run(argv[2] if argc > 2 else 'stratified') else 0
    else:
        rc = cmd_compare()
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
