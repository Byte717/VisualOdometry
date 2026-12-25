"""Review E8a round 2: independent rerun of a stratified sample of E8a nets (and of the repair runs), compared
bit for bit with the builder's records.

My own code for: the SGD update (written out from torch's documented rule, no torch.optim.SGD), the training loop,
the K-FAC moment recording (retain_grad on the pre-activations, no hooks), the damped matrix roots, both greedy
allocators (E6d values rule, E7b bytes rule), the int8 factors, the four arms, c_l, erank90, the plain and placebo
projections, a_T (recurrence) and the decay grids (bisection, 3 significant digits).
Imported from the frozen test bed only: common.TASKS (data), common.MLP (seeded init), common.Batches (minibatch
stream), common.loss_fn, common.evaluate. AdamW is torch.optim.AdamW, as the SPEC prescribes.

Usage (from this folder):
  rerun.py sgd      SGD: every task x 9 decays x 2 final seeds + 1 tuning seed per cell; proj columns too
  rerun.py adam     AdamW grid: every task x 4 decays x 2 final seeds; lr-tuning: every task x 3 lr x 1 tuning seed
  rerun.py edge     repair runs: lr 1e-2 digits10/global x 4 decays x 2 final seeds, 3 tuning nets, and all 10 final
                    seeds of the three edge-lr cells behind the closing-paragraph claim (global aT0.7, aT0.3; digits10
                    aT0.03)
Output: rerun_<part>.jsonl (one row per net with the per-field comparison), logs/rerun_<part>.log.
"""
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402  (frozen test bed: data, init, stream, loss, evaluate)

TASKS = ['digits10', 'planted', 'global']
RECIPE = {'digits10': (0.03, 4000), 'planted': (0.03, 4000), 'global': (0.1, 2000)}  # SPEC_E8 section 0
FINAL = list(range(10))
TUNE = [100, 101, 102]
MU = 0.9


# ----------------------------------------------------------------------------- a_T and grids

def aT_sgd(eta, lam, T):
    a, b = 1.0, 0.0
    for _ in range(T):
        b = MU * b + lam * a
        a = a - eta * b
    return a


def sig3(x):
    return float(f'{x:.3g}')


def lam_sgd(eta, T, target):
    lo, hi = 1e-8, 1e-2
    for _ in range(300):
        mid = math.sqrt(lo * hi)
        if aT_sgd(eta, mid, T) > target:
            lo = mid
        else:
            hi = mid
    return sig3(math.sqrt(lo * hi))


def sgd_cells(task):
    eta, T = RECIPE[task]
    out = [(f'wd{w:g}', w) for w in (0.0, 1e-3, 1e-2, 3e-2)]
    out += [(f'aT{t:g}', lam_sgd(eta, T, t)) for t in (0.9, 0.7, 0.5, 0.1, 0.03)]
    return [(d, l, aT_sgd(eta, l, T)) for d, l in out]


def adam_cells(task, lr):
    _, T = RECIPE[task]
    out = []
    for t in (1.0, 0.7, 0.3, 0.03):
        lam = 0.0 if t == 1.0 else sig3((1 - t ** (1 / T)) / lr)
        a32 = float(np.float32(1 - lr * lam)) ** T
        out.append((f'aT{t:g}', lam, a32, (1 - lr * lam) ** T))
    return out


# ----------------------------------------------------------------------------- training

def forward_rec(m, x):
    """Same ops as common.MLP.forward; returns output, layer inputs and pre-activations (grad retained)."""
    hs, zs = [], []
    n = len(m.layers)
    for i, L in enumerate(m.layers):
        hs.append(x)
        z = L(x)
        z.retain_grad()
        zs.append(z)
        x = Fn.relu(z) if i < n - 1 else z
    out = x.squeeze(-1) if x.shape[-1] == 1 else x
    return out, hs, zs


def train(D, seed, steps, opt_kind, lr, lam):
    m = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    W0 = [L.weight.detach().clone() for L in m.layers]
    params = list(m.parameters())
    nL = len(m.layers)
    Sh = [torch.zeros(L.in_features, L.in_features, dtype=torch.float64) for L in m.layers]
    Sg = [torch.zeros(L.out_features, L.out_features, dtype=torch.float64) for L in m.layers]
    cnt = 0
    start = int(0.7 * steps)
    bat = C.Batches(len(D['Xtr']), 64, seed)
    if opt_kind == 'adamw':
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=lam)
    bufs = [None] * len(params)
    m.train()
    for s in range(steps):
        b = next(bat)
        for p in params:
            p.grad = None
        rec = s >= start
        out, hs, zs = forward_rec(m, D['Xtr'][b])
        C.loss_fn(out, D['ytr'][b], D['n_out']).backward()
        if rec:
            for i in range(nL):
                h = hs[i].detach().double()
                Sh[i] += h.T @ h
                d = zs[i].grad.detach().double()
                d = d.reshape(d.shape[0], -1) * d.shape[0]
                Sg[i] += d.T @ d
            cnt += len(b)
        with torch.no_grad():
            if opt_kind == 'sgd':
                for j, p in enumerate(params):
                    g = p.grad
                    if lam != 0:
                        g = g.add(p, alpha=lam)
                    if bufs[j] is None:
                        bufs[j] = torch.clone(g).detach()
                    else:
                        bufs[j].mul_(MU).add_(g, alpha=1.0)
                    p.add_(bufs[j], alpha=-lr)
        if opt_kind == 'adamw':
            opt.step()
    return m, W0, [x / cnt for x in Sh], [x / cnt for x in Sg]


# ----------------------------------------------------------------------------- measurement

def root_pair(S, damp=0.01):
    S = S + damp * torch.diagonal(S).mean() * torch.eye(len(S), dtype=S.dtype)
    e, V = torch.linalg.eigh(S)
    e = e.clamp_min(1e-12)
    return (V * e.sqrt()) @ V.T, (V * e.rsqrt()) @ V.T


def erank90(S):
    S2 = S.pow(2)
    c = torch.cumsum(S2, 0) / S2.sum()
    return int((c < 0.9).sum()) + 1


def greedy_values(spectra, costs, caps, budget):
    r = [1] * len(costs)
    used = sum(costs)
    items = []
    for l, sv in enumerate(spectra):
        for k in range(1, caps[l]):
            items.append((float(sv[k]) ** 2 / costs[l], l, k))
    items.sort(reverse=True)
    for _, l, k in items:
        if k == r[l] and used + costs[l] <= budget:
            r[l] += 1
            used += costs[l]
    return r


def greedy_bytes(spectra, costs, caps, budget):
    L = len(costs)
    r = [1] * L if sum(costs) <= budget else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    items = sorted((-(float(spectra[l][k]) ** 2) / costs[l], l, k) for l in range(L) for k in range(r[l], caps[l]))
    for _, l, k in items:
        if k == r[l] and used + costs[l] <= budget:
            r[l] += 1
            used += costs[l]
    return r, used


def q8(v):
    amax = float(v.abs().max())
    if amax == 0.0:
        return v.clone()
    sc = amax / 127
    return torch.clamp(torch.round(v / sc), -127, 127) * sc


def evalW(m, Wn, D):
    saved = [L.weight.detach().clone() for L in m.layers]
    with torch.no_grad():
        for L, w in zip(m.layers, Wn):
            L.weight.copy_(w.float())
        va = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
        te = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
        for L, w in zip(m.layers, saved):
            L.weight.copy_(w)
    return va, te


@torch.no_grad()
def measure(m, W0, Sh, Sg, D, a_T, placebo_seed):
    out = {}
    out['val'] = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    out['test'] = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    Ws = [L.weight.detach().double() for L in m.layers]
    W0d = [w.double() for w in W0]
    out['diverged'] = not all(bool(torch.isfinite(x).all()) for x in [L.weight for L in m.layers] +
                              [L.bias for L in m.layers] + Sh + Sg)
    if out['diverged']:
        return out, []
    shapes = [tuple(w.shape) for w in Ws]
    costs = [a + b for a, b in shapes]
    caps = [min(a, b) for a, b in shapes]
    met = [(root_pair(sh), root_pair(sg)) for sh, sg in zip(Sh, Sg)]
    cs, cpl, ckp, cpp = [], [], [], []
    P0 = [L.weight.detach().double() for L in C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=placebo_seed).layers]
    for l in range(len(Ws)):
        (A, _), (B, _) = met[l]
        for base, ck, cp in ((W0d[l], cs, cpl), (P0[l], ckp, cpp)):
            K0 = B @ base @ A
            KW = B @ Ws[l] @ A
            den = float((K0 * K0).sum())
            ck.append(float(np.float32(float((KW * K0).sum()) / den)) if den > 0 else 0.0)
            cp.append(float((Ws[l] * base).sum()) / float((base * base).sum()))
    out.update(c=cs, c_plain=cpl, c_kfac_plc=ckp, c_plain_plc=cpp)
    lay = []
    mats = {'W': Ws, 'dW': [w - w0 for w, w0 in zip(Ws, W0d)], 'R': [w - a_T * w0 for w, w0 in zip(Ws, W0d)]}
    for l in range(len(Ws)):
        (A, _), (B, _) = met[l]
        mn = min(shapes[l])
        d = {}
        for k, M in mats.items():
            d['rerank_' + k] = erank90(torch.linalg.svdvals(M[l])) / mn
            d['rerank_k' + k] = erank90(torch.linalg.svdvals(B @ M[l] @ A)) / mn
        nW = float(Ws[l].norm())
        d['rel_R'] = float(mats['R'][l].norm()) / nW if nW > 0 else None
        lay.append(d)
    out['layers'] = lay
    bases = {'kfac-W': [torch.zeros_like(w) for w in Ws], 'seed': W0d, 'seedA': [a_T * w0 for w0 in W0d],
             'seedC': [c * w0 for c, w0 in zip(cs, W0d)]}
    svd = {}
    for arm, bs in bases.items():
        Ms = [Ws[l] if arm == 'kfac-W' else Ws[l] - bs[l] for l in range(len(Ws))]
        svd[arm] = [torch.linalg.svd(met[l][1][0] @ Ms[l] @ met[l][0][0], full_matrices=False) for l in range(len(Ws))]
    rows = []
    for rho in (0.05, 0.1, 0.2):
        budget = sum(max(1, round(rho * c)) * cc for c, cc in zip(caps, costs))
        for arm in ('kfac-W', 'seed', 'seedA', 'seedC'):
            ranks = greedy_values([s[1] for s in svd[arm]], costs, caps, budget)
            Wn = []
            for l, r in enumerate(ranks):
                U, S, Vh = svd[arm][l]
                (A, Ai), (B, Bi) = met[l]
                low = Bi @ ((U[:, :r] * S[:r]) @ Vh[:r]) @ Ai
                Wn.append(low if arm == 'kfac-W' else bases[arm][l] + low)
            va, te = evalW(m, Wn, D)
            rows.append(dict(protocol='values', k=rho, arm=arm, ranks=ranks, val=va, test=te,
                             stored=sum(r * c for r, c in zip(ranks, costs)), budget=budget))
    budget = int(math.floor(0.05 * 4 * sum(a * b for a, b in shapes) + 1e-9))
    bc = [a + b + 8 for a, b in shapes]
    for arm in ('kfac-W', 'seed', 'seedA', 'seedC'):
        sb = {'kfac-W': 0, 'seed': 8, 'seedA': 8, 'seedC': 8 + 4 * len(Ws)}[arm]
        ranks, used = greedy_bytes([s[1] for s in svd[arm]], bc, caps, budget - sb)
        Wn = []
        for l, r in enumerate(ranks):
            P, S, Qh = svd[arm][l]
            (A, Ai), (B, Bi) = met[l]
            sq = S[:r].sqrt()
            U = Bi @ (P[:, :r] * sq)
            V = (sq[:, None] * Qh[:r]) @ Ai
            if r > 0:
                nu, nv = U.norm(dim=0), V.norm(dim=1)
                cc = torch.where((nu > 0) & (nv > 0), (nv / nu.clamp_min(1e-300)).sqrt(), torch.ones_like(nu))
                U, V = U * cc, V / cc[:, None]
                Uq, Vq = U.clone(), V.clone()
                for j in range(r):
                    Uq[:, j] = q8(U[:, j])
                    Vq[j, :] = q8(V[j, :])
                U, V = Uq, Vq
            Wn.append(bases[arm][l] + U @ V)
        va, te = evalW(m, Wn, D)
        rows.append(dict(protocol='bytes_int8', k=0.05, arm=arm, ranks=ranks, val=va, test=te, bytes=used + sb,
                         budget=budget))
    return out, rows


# ----------------------------------------------------------------------------- builder's records

def load(names):
    net, comp = {}, {}
    for n in names:
        for r in (json.loads(l) for l in open(os.path.join(ROOT, 'results', n + '.jsonl')) if l.strip()):
            if r['kind'] == 'net' and 'error' not in r:
                net[(r['opt'], r['task'], r['decay_id'], r['lr'], r['seed'])] = r
            elif r['kind'] == 'comp':
                k2 = r['rho'] if r['protocol'] == 'values' else r['beta']
                comp[(r['opt'], r['task'], r['decay_id'], r['lr'], r['seed'], r['protocol'], r['arm'], k2)] = r
    return net, comp


def compare(key, mine, rows, bnet, bcomp, split, proj=None):
    opt, task, did, lr, s = key
    b = bnet[key]
    res = dict(n_fields=0, n_equal=0, diffs=[])

    def chk(name, x, y, exact=True):
        res['n_fields'] += 1
        ok = (x == y) if exact else (abs(x - y) <= 1e-12 * max(1, abs(y)))
        res['n_equal'] += ok
        if not ok:
            res['diffs'].append((name, x, y))
    chk('dense val', mine['val'], b['val'])
    if split == 'final':
        chk('dense test', mine['test'], b['test'])
    chk('diverged', mine['diverged'], b['diverged'])
    if mine['diverged']:
        return res
    chk('c_l (6 layers)', mine['c'], b['c'])
    for l in range(6):
        for k in ('rerank_W', 'rerank_dW', 'rerank_R', 'rerank_kW', 'rerank_kdW', 'rerank_kR'):
            chk(f'L{l} {k}', mine['layers'][l][k], b['layers'][l][k])
        if b['layers'][l]['rel_R'] is not None:
            chk(f'L{l} rel_R', mine['layers'][l]['rel_R'], b['layers'][l]['rel_R'], exact=False)
    for r in rows:
        bc = bcomp[(opt, task, did, lr, s, r['protocol'], r['arm'], r['k'])]
        tag = f"{r['protocol']} {r['k']} {r['arm']}"
        chk(tag + ' ranks', r['ranks'], bc['ranks'])
        chk(tag + ' val', r['val'], bc['val'])
        if split == 'final':
            chk(tag + ' test', r['test'], bc['test'])
        else:
            chk(tag + ' no test in record', 'test' in bc, False)
        chk(tag + ' budget', r['budget'], bc['budget'])
        if r['protocol'] == 'bytes_int8':
            chk(tag + ' bytes', r['bytes'], bc['bytes'])
        else:
            chk(tag + ' stored', r['stored'], bc['stored'])
    if proj is not None:
        for k in ('c_plain', 'c_kfac_plc', 'c_plain_plc'):
            exact = k != 'c_kfac_plc'
            if exact:
                chk('proj ' + k, mine[k], proj[k])
            else:
                for l in range(6):  # the builder rounds the placebo c to fp32 like c_l; mine too
                    chk(f'proj {k} L{l}', mine[k][l], proj[k][l])
        chk('proj test', mine['test'], proj['test'])
    return res


# ----------------------------------------------------------------------------- jobs

def jobs_sgd():
    out = []
    for j, task in enumerate(TASKS):
        eta, T = RECIPE[task]
        cells = sorted(sgd_cells(task), key=lambda c: -c[2])
        for i, (did, lam, aT) in enumerate(cells):
            for s in ((i + 3 * j) % 10, (i + 3 * j + 5) % 10, 100 + (i + j) % 3):
                out.append(('sgd', task, did, eta, lam, aT, T, s))
    return out


def jobs_adam(names=('e8a_adamtune',)):
    rows = [json.loads(l) for n in names for l in open(os.path.join(ROOT, 'results', n + '.jsonl')) if l.strip()]
    out = []
    picks = {}
    for j, task in enumerate(TASKS):
        _, T = RECIPE[task]
        v = {}
        for r in rows:
            if r['kind'] == 'net' and r['task'] == task:
                v.setdefault(r['lr'], []).append(r['val'])
        assert all(len(x) == 3 for x in v.values()) and len(v) == 3
        lr = max(v, key=lambda x: (np.mean(v[x]), -x))
        picks[task] = lr
        for i, (did, lam, a32, a64) in enumerate(adam_cells(task, lr)):
            for s in ((i + 3 * j + 2) % 10, (i + 3 * j + 7) % 10):
                out.append(('adamw', task, did, lr, lam, a32, T, s))
        for i, lr_t in enumerate((3e-4, 1e-3, 3e-3)):
            out.append(('adamw', task, 'aT1', lr_t, 0.0, 1.0, T, 100 + (i + j) % 3))
    return out, picks


def jobs_edge():
    out = []
    for j, task in enumerate(('digits10', 'global')):
        _, T = RECIPE[task]
        for i, (did, lam, a32, a64) in enumerate(adam_cells(task, 0.01)):
            full = (task, did) in (('global', 'aT0.7'), ('global', 'aT0.3'), ('digits10', 'aT0.03'))
            seeds = FINAL if full else [(i + 4 * j + 1) % 10, (i + 4 * j + 6) % 10]
            for s in seeds:
                out.append(('adamw', task, did, 0.01, lam, a32, T, s))
    out.append(('adamw', 'planted', 'aT1', 1e-4, 0.0, 1.0, 4000, 101))
    out.append(('adamw', 'digits10', 'aT1', 0.01, 0.0, 1.0, 4000, 102))
    out.append(('adamw', 'global', 'aT0.3', 0.01, adam_cells('global', 0.01)[2][1], adam_cells('global', 0.01)[2][2],
                2000, 100))
    return out


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part = argv[1]
    if part == 'sgd':
        jobs = jobs_sgd()
        bnet, bcomp = load(['e8a_sgd_a', 'e8a_sgd_b'])
        proj = {(r['task'], r['decay_id'], r['seed']): r for r in
                (json.loads(l) for l in open(os.path.join(ROOT, 'results', 'e8a_r1_proj.jsonl')) if l.strip())}
    elif part == 'adam':
        jobs, picks = jobs_adam()
        print('my AdamW lr picks from the tuning records:', picks, flush=True)
        bnet, bcomp = load(['e8a_adam_a', 'e8a_adamtune'])
        proj = {}
    elif part == 'smoke':
        jobs = [j for j in jobs_sgd() if j[1] == 'digits10' and j[2] == 'aT0.7'][:1] + \
            [j for j in jobs_adam()[0] if j[1] == 'global' and j[2] == 'aT0.7'][:1]
        bnet, bcomp = load(['e8a_sgd_a', 'e8a_sgd_b', 'e8a_adam_a'])
        proj = {(r['task'], r['decay_id'], r['seed']): r for r in
                (json.loads(l) for l in open(os.path.join(ROOT, 'results', 'e8a_r1_proj.jsonl')) if l.strip())}
    else:
        jobs = jobs_edge()
        bnet, bcomp = load(['e8a_r1_adamedge'])
        proj = {}
    outp = os.path.join(HERE, f'rerun_{part}.jsonl')
    f = open(outp, 'w', buffering=1)
    tot_f = tot_e = n_net = n_bad = n_err = 0
    data = {}
    for (opt, task, did, lr, lam, aT, T, s) in jobs:
        key = (opt, task, did, lr, s)
        split = 'tune' if s in TUNE else 'final'
        t0 = time.time()
        try:
            b = bnet[key]
            gridchk = dict(lam_equal=b['lam'] == lam, aT_rel=abs(aT - b['a_T']) / max(abs(b['a_T']), 1e-300),
                           steps_equal=b['steps'] == T)
            if (task, s) not in data:
                data[(task, s)] = C.TASKS[task](s)
            D = data[(task, s)]
            m, W0, Sh, Sg = train(D, s, T, opt, lr, lam)
            mine, rows = measure(m, W0, Sh, Sg, D, aT, s + 1000)  # my own a_T (recurrence / fl32 factor)
            pr = proj.get((task, did, s)) if (opt == 'sgd' and split == 'final') else None
            res = compare(key, mine, rows, bnet, bcomp, split, pr)
        except Exception as e:
            n_err += 1
            f.write(json.dumps(dict(opt=opt, task=task, decay_id=did, lr=lr, seed=s, error=repr(e),
                                    tb=traceback.format_exc())) + '\n')
            print('ERROR', key, repr(e), flush=True)
            continue
        n_net += 1
        tot_f += res['n_fields']
        tot_e += res['n_equal']
        n_bad += bool(res['diffs']) or not gridchk['lam_equal'] or gridchk['aT_rel'] > 1e-12 or not gridchk['steps_equal']
        row = dict(opt=opt, task=task, decay_id=did, lr=lr, lam=lam, a_T_mine=aT, seed=s, split=split, **gridchk,
                   n_fields=res['n_fields'], n_equal=res['n_equal'], diffs=[list(map(str, d)) for d in res['diffs']],
                   n_comp_rows=len(rows), secs=round(time.time() - t0, 2))
        f.write(json.dumps(row) + '\n')
        print(key, split, f"fields {res['n_equal']}/{res['n_fields']}", 'lam ok', gridchk['lam_equal'],
              f"aT rel {gridchk['aT_rel']:.1e}", 'diffs', res['diffs'][:3], f't {row["secs"]}', flush=True)
    print(f'SUMMARY part {part}: nets {n_net}, nets with any difference {n_bad}, fields equal {tot_e}/{tot_f}, '
          f'errors {n_err}', flush=True)
    rc = 0 if n_err == 0 else 1
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
