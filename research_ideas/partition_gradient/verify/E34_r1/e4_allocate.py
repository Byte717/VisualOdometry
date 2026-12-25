"""E4: spend a compression budget by gradient usefulness (SPEC section E4, idea 2 applied).

Uses E3's trained nets (results/e3_nets/) and E3's per-layer scores (results/e3_importance.jsonl).

Budget. "Hidden weight parameters" = the weights of every layer except the output (readout) layer
(MLP: the 5 hidden Linear layers; CNN: the 3 conv layers). Biases and the readout are never compressed.
B = frac * sum_l m_l n_l with frac in {0.25, 0.10}. A layer's cost: dense m n; rank r costs r (m + n)
(used only where it saves parameters, else the layer stays dense); pruning keeps k weights, cost k.
Every layer keeps at least the cost of rank 1 (m + n) so no layer is switched off.

Allocations (each gives per-layer budgets b_l, sum <= B):
  uniform       b_l proportional to m_l n_l (same kept fraction in every layer)
  global        prune: one magnitude threshold over all hidden weights;
                rank: one threshold on normalised singular values sigma_i / sigma_1 over all layers
  prop_U        b_l proportional to U_l = -lca_va_l (E3; clipped below at 1e-3 * max U)
  prop_taylor   b_l proportional to taylor_l (E3)
  inv_U, inv_taylor   b_l proportional to 1 / score
  random        10 Dirichlet(1,...,1) shares (control)
  greedy        oracle on val (reference only): from the floor, repeatedly give the next rank (rank) or
                the next chunk of (B - floors)/20 weights (prune) to the layer with the largest val-loss
                decrease per added parameter, while it fits
Shares are turned into budgets by water-filling: b_l = clip(lam * s_l, m_l + n_l, m_l n_l), sum = B.

Modes
  ftlr  NET     tuning seeds: pick ONE fine-tuning lr per net in {lr_train, lr_train/3, lr_train/10} by the mean
                val accuracy after fine-tuning over all non-oracle arms, both methods and both budgets
  run   NET [final|tune|seeds]   all arms; test read once per (arm, seed) without and with fine-tuning
  analyze       H4 tables (markdown on stdout)
"""
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C
import e3_importance as E3

FRACS = (0.25, 0.10)
METHODS = ('rank', 'prune')
N_RANDOM = 10
FT_STEPS = 300
ARMS_FIXED = ('uniform', 'global', 'prop_U', 'prop_taylor', 'inv_U', 'inv_taylor')


# ----------------------------------------------------------------------------- compressed network

class LayerW(nn.Module):
    def __init__(self, W2, spec):
        super().__init__()
        self.mode = spec[0]
        if self.mode == 'rank':
            r = spec[1]
            U, S, Vh = torch.linalg.svd(W2, full_matrices=False)
            sq = S[:r].sqrt()
            self.A = nn.Parameter((U[:, :r] * sq).clone())
            self.B = nn.Parameter((sq[:, None] * Vh[:r]).clone())
        elif self.mode == 'prune':
            k = spec[1]
            mask = torch.zeros(W2.numel())
            mask[W2.abs().flatten().argsort(descending=True)[:k]] = 1.0
            mask = mask.view_as(W2)
            self.register_buffer('mask', mask)
            self.W = nn.Parameter((W2 * mask).clone())
        else:
            self.W = nn.Parameter(W2.clone())

    def weight(self):
        if self.mode == 'rank':
            return self.A @ self.B
        if self.mode == 'prune':
            return self.W * self.mask
        return self.W


class CompNet(nn.Module):
    """Base net with its hidden layers replaced by dense / low-rank / masked weights (biases + readout kept)."""

    def __init__(self, base, specs):
        super().__init__()
        layers = E3.weight_layers(base)
        self.cnn = isinstance(base, E3.CNN)
        self.shapes = [tuple(L.weight.shape) for L in layers]
        specs = list(specs) + [('dense',)]
        self.lw = nn.ModuleList(LayerW(E3.mat2d(L.weight.detach()), s) for L, s in zip(layers, specs))
        self.bs = nn.ParameterList(nn.Parameter(L.bias.detach().clone()) for L in layers)

    def forward(self, x):
        nL = len(self.lw)
        if self.cnn:
            x = x.view(-1, 1, 8, 8)
            for l in range(nL - 1):
                x = F.relu(F.conv2d(x, self.lw[l].weight().view(self.shapes[l]), self.bs[l], padding=1))
            out = F.linear(x.flatten(1), self.lw[-1].weight(), self.bs[-1])
        else:
            for l in range(nL - 1):
                x = F.relu(F.linear(x, self.lw[l].weight(), self.bs[l]))
            out = F.linear(x, self.lw[-1].weight(), self.bs[-1])
        return out.squeeze(-1) if out.shape[-1] == 1 else out


# ----------------------------------------------------------------------------- allocation

def kept(spec, m, n):
    if spec[0] == 'dense':
        return m * n
    if spec[0] == 'rank':
        return spec[1] * (m + n)
    return spec[1]


def spec_from_budget(method, b, m, n):
    if b >= m * n:
        return ('dense',)
    if method == 'rank':
        r = max(1, int(math.floor(b / (m + n) + 1e-9)))
        return ('rank', r) if r * (m + n) < m * n else ('dense',)
    return ('prune', max(1, int(math.floor(b + 1e-9))))


def waterfill(shares, floor, cap, B):
    s = np.maximum(np.asarray(shares, float), 0.0)
    floor, cap = np.asarray(floor, float), np.asarray(cap, float)
    if s.sum() <= 0:
        s = np.ones_like(s)
    if cap.sum() <= B:
        return cap.copy()
    tot = lambda lam: np.clip(lam * s, floor, cap).sum()
    lo, hi = 0.0, 1.0
    while tot(hi) < B and hi < 1e18:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if tot(mid) > B:
            hi = mid
        else:
            lo = mid
    return np.clip(lo * s, floor, cap)


def fill_ranks(specs, b, dims, B):
    """Largest-remainder rounding: hand the budget lost to integer ranks back, one rank at a time, to the
    layers with the largest fractional remainder b_l / (m + n) - r_l (keeps the allocation's intent)."""
    specs = list(specs)
    used = sum(kept(s, m, n) for s, (m, n) in zip(specs, dims))
    while True:
        cand = []
        for l, (s, (m, n)) in enumerate(zip(specs, dims)):
            if s[0] != 'rank' or (s[1] + 1) * (m + n) >= m * n or used + (m + n) > B:
                continue
            cand.append((b[l] / (m + n) - s[1], l))
        if not cand:
            return specs
        _, l = max(cand)
        m, n = dims[l]
        specs[l] = ('rank', specs[l][1] + 1)
        used += m + n


def global_prune(W2s, floor, cap, B):
    vals = torch.cat([W.abs().flatten() for W in W2s]).sort(descending=True).values

    def ks(tau):
        return [int(max(f, min(c, int((W.abs() >= tau).sum())))) for W, f, c in zip(W2s, floor, cap)]

    lo, hi = 0, len(vals) - 1  # largest index j with sum(ks(vals[j])) <= B
    if sum(ks(vals[0])) > B:
        return ks(vals[0])
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(ks(vals[mid])) <= B:
            lo = mid
        else:
            hi = mid - 1
    return ks(vals[lo])


def global_rank(W2s, dims, B):
    svs = [torch.linalg.svdvals(W) for W in W2s]
    nsv = [s / s[0] for s in svs]
    vals = torch.cat(nsv).sort(descending=True).values

    def specs(tau):
        out = []
        for s, (m, n) in zip(nsv, dims):
            r = max(1, int((s >= tau).sum()))
            out.append(('rank', r) if r * (m + n) < m * n else ('dense',))
        return out

    cost = lambda sp: sum(kept(x, m, n) for x, (m, n) in zip(sp, dims))
    lo, hi = 0, len(vals) - 1
    if cost(specs(vals[0])) > B:
        return specs(vals[0])
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(specs(vals[mid])) <= B:
            lo = mid
        else:
            hi = mid - 1
    return specs(vals[lo])


@torch.no_grad()
def greedy(method, base, D, dims, B):
    m = copy.deepcopy(base)
    layers = E3.weight_layers(m)[:-1]
    W0 = [L.weight.detach().clone() for L in layers]
    W2 = [E3.mat2d(W) for W in W0]
    svd = [torch.linalg.svd(W, full_matrices=False) for W in W2] if method == 'rank' else None
    order = [W.abs().flatten().argsort(descending=True) for W in W2]
    floor = [a + b for a, b in dims]
    chunk = max(1, int((B - sum(floor)) / 20))

    def weff(l, spec):
        if spec[0] == 'dense':
            return W2[l]
        if spec[0] == 'rank':
            U, S, Vh = svd[l]
            r = spec[1]
            return (U[:, :r] * S[:r]) @ Vh[:r]
        mask = torch.zeros(W2[l].numel())
        mask[order[l][:spec[1]]] = 1.0
        return W2[l] * mask.view_as(W2[l])

    def setl(l, spec):
        layers[l].weight.copy_(weff(l, spec).view_as(W0[l]))

    def vloss():
        lo = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[1]
        return lo if np.isfinite(lo) else float('inf')

    specs = [('rank', 1) if method == 'rank' else ('prune', f) for f in floor]
    specs = [s if kept(s, *d) < d[0] * d[1] else ('dense',) for s, d in zip(specs, dims)]
    for l, s in enumerate(specs):
        setl(l, s)
    cur = vloss()
    used = sum(kept(s, *d) for s, d in zip(specs, dims))
    n_eval = 0
    while True:
        best = None
        for l, (a, b) in enumerate(dims):
            s = specs[l]
            if s[0] == 'dense':
                continue
            if method == 'rank':
                cand = ('rank', s[1] + 1) if (s[1] + 1) * (a + b) < a * b else ('dense',)
            else:
                k2 = min(a * b, s[1] + chunk)
                cand = ('dense',) if k2 >= a * b else ('prune', k2)
            add = kept(cand, a, b) - kept(s, a, b)
            if add <= 0 or used + add > B:
                continue
            setl(l, cand)
            lo = vloss()
            n_eval += 1
            setl(l, s)
            gain = (cur - lo) / add
            if best is None or gain > best[0]:
                best = (gain, l, cand, lo, add)
        if best is None:
            break
        _, l, cand, lo, add = best
        specs[l] = cand
        setl(l, cand)
        cur, used = lo, used + add
    return specs, n_eval


# ----------------------------------------------------------------------------- runs

def load_e3(net, seed):
    rows = [r for r in C.read_jsonl('e3_importance') if r.get('kind') == 'score' and r['net'] == net
            and r['seed'] == seed]
    r = rows[-1]
    D = E3.load_data(net, seed)
    model = E3.build(net, D, seed)
    sd = torch.load(os.path.join(C.ROOT, r['state_dict']), weights_only=True)
    model.load_state_dict(sd)
    return r, D, model


def finetune_eval(cn, D, lr, seed, read_test):
    out = {}
    out['val0'] = C.evaluate(cn, D['Xva'], D['yva'], D['n_out'])[0]
    out['test0'] = C.evaluate(cn, D['Xte'], D['yte'], D['n_out'])[0] if read_test else None
    if lr is None:
        return out
    b = C.Batches(len(D['Xtr']), 64, seed + 4242)  # same fine-tuning stream for every arm (paired)
    C.sgd_steps(cn, D['Xtr'], D['ytr'], D['n_out'], b, FT_STEPS, lr)
    va, vl = C.evaluate(cn, D['Xva'], D['yva'], D['n_out'])
    out['val_ft'] = va
    out['ft_diverged'] = not np.isfinite(vl)
    out['test_ft'] = C.evaluate(cn, D['Xte'], D['yte'], D['n_out'])[0] if read_test else None
    return out


def allocations(r, net, seed, model, method, frac):
    layers = E3.weight_layers(model)[:-1]
    W2s = [E3.mat2d(L.weight.detach()) for L in layers]
    dims = [tuple(W.shape) for W in W2s]
    size = np.array([m * n for m, n in dims], float)
    floor = np.array([m + n for m, n in dims], float)
    B = frac * size.sum()
    nh = len(dims)
    U = np.array(r['scores']['U_va'][:nh], float)
    Uc = np.maximum(U, 1e-3 * U.max()) if U.max() > 0 else np.ones(nh)
    T = np.array(r['scores']['taylor'][:nh], float)
    Tc = np.maximum(T, 1e-3 * T.max()) if T.max() > 0 else np.ones(nh)
    shares = {'uniform': size, 'prop_U': Uc, 'prop_taylor': Tc, 'inv_U': 1 / Uc, 'inv_taylor': 1 / Tc}
    rng = np.random.default_rng([seed, 4242, list(E3.NETS).index(net)])
    for k in range(N_RANDOM):
        shares[f'random_{k}'] = rng.dirichlet(np.ones(nh))
    out = {}
    for arm, s in shares.items():
        b = waterfill(s, floor, size, B)
        sp = [spec_from_budget(method, bl, m, n) for bl, (m, n) in zip(b, dims)]
        if method == 'rank':
            sp = fill_ranks(sp, b, dims, B)
        out[arm] = sp
    if method == 'prune':
        ks = global_prune(W2s, floor, size, B)
        out['global'] = [('dense',) if k >= m * n else ('prune', k) for k, (m, n) in zip(ks, dims)]
    else:
        out['global'] = global_rank(W2s, dims, B)
    return out, dims, B


def run_one(net, seed, lr_ft, read_test, arms_filter=None, rec=None, extra=None):
    r, D, model = load_e3(net, seed)
    rows = []
    for method in METHODS:
        for frac in FRACS:
            t0 = time.time()
            alloc, dims, B = allocations(r, net, seed, model, method, frac)
            if arms_filter is None:
                g_specs, n_eval = greedy(method, model, D, dims, B)
                alloc['greedy'] = g_specs
            for arm, specs in alloc.items():
                if arms_filter is not None and arm not in arms_filter:
                    continue
                kp = sum(kept(s, m, n) for s, (m, n) in zip(specs, dims))
                assert kp <= B + 1e-6, (arm, kp, B)
                cn = CompNet(model, specs)
                res = finetune_eval(cn, D, lr_ft, seed, read_test)
                row = dict(kind='arm', net=net, seed=seed, method=method, frac=frac, arm=arm.split('_')[0]
                           if arm.startswith('random_') else arm, k=int(arm.split('_')[1]) if arm.startswith('random_')
                           else None, specs=[list(s) for s in specs], kept=kp, budget=B, kept_frac_of_budget=kp / B,
                           lr_ft=lr_ft, **res, **(extra or {}))
                rows.append(row)
                if rec is not None:
                    rec.write(**row)
            print(f'{net} s{seed} {method} {frac}: {time.time() - t0:.1f}s', flush=True)
    return rows


def mode_ftlr(net):
    rec = C.Recorder('verify_E34_r1', [__file__, E3.__file__, C.__file__])
    ch = E3.read_choice()[net]
    res = {}
    keep = set(ARMS_FIXED) | {f'random_{k}' for k in range(N_RANDOM)}
    for lr_ft in (ch['lr'], ch['lr'] / 3, ch['lr'] / 10):
        for seed in E3.TUNE_SEEDS:
            rows = run_one(net, seed, lr_ft, read_test=False, arms_filter=keep)
            for row in rows:
                res.setdefault(lr_ft, []).append(row['val_ft'])
                rec.write(**{**row, 'kind': 'ftlr_trial'})
    best = max(res, key=lambda k: (round(float(np.mean(res[k])), 6), -k))
    rec.write(kind='ftlr_choice', net=net, lr_ft=best, table={str(k): float(np.mean(v)) for k, v in res.items()})
    print(net, 'ft lr choice', best, {k: float(np.mean(v)) for k, v in res.items()}, flush=True)
    return 0


def read_ftlr():
    ch = {}
    for r in C.read_jsonl('e4_allocate'):
        if r.get('kind') == 'ftlr_choice':
            ch[r['net']] = r['lr_ft']
    return ch


def mode_run(net, seeds):
    rec = C.Recorder('verify_E34_r1', [__file__, E3.__file__, C.__file__])
    lr_ft = read_ftlr()[net]
    for seed in seeds:
        t0 = time.time()
        final = seed in E3.FINAL_SEEDS
        run_one(net, seed, lr_ft, read_test=final, rec=rec, extra={'split': 'final' if final else 'tune'})
        print(f'{net} seed {seed} done {time.time() - t0:.1f}s', flush=True)
    return 0


# ----------------------------------------------------------------------------- analysis

def verdict(c):
    return 'WORKS' if (c['mean'] >= 0.5 and c['lo'] > 0) else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')


def mode_analyze(out_json=None):
    rows = [r for r in C.read_jsonl('e4_allocate') if r.get('kind') == 'arm' and r.get('split') == 'final']
    by = {}
    for r in rows:  # last write wins per key
        by[(r['net'], r['seed'], r['method'], r['frac'], r['arm'], r['k'])] = r
    nets = [n for n in E3.NETS if any(k[0] == n for k in by)]
    arms = list(ARMS_FIXED) + ['random', 'greedy']

    def complete(net, s):
        return all((net, s, m, f, a, None) in by for m in METHODS for f in FRACS for a in ARMS_FIXED + ('greedy',))

    seeds_of = {net: [s for s in E3.FINAL_SEEDS if complete(net, s)] for net in nets}
    common = [s for s in E3.FINAL_SEEDS if all(s in seeds_of[n] for n in nets)]
    summary = {'seeds': seeds_of, 'pooled_seeds': common}
    print('# E4 analysis (auto-generated by e4_allocate.py analyze)\n')
    print('Accuracies in percentage points (test split). Seeds per net: ' +
          '; '.join(f'{n}: {seeds_of[n]}' for n in nets) + f'. Pooled columns use the seeds common to all nets: '
          f'{common}. Differences are paired per seed; mean [95% bootstrap CI]. Marks: WORKS if mean >= +0.5 and '
          'CI lower > 0; FAILS if CI upper < +0.5. random = mean over the random draws of that seed.\n')
    e3 = {(r['net'], r['seed']): r for r in C.read_jsonl('e3_importance') if r.get('kind') == 'score'}
    comps = [('prop_U', 'uniform'), ('prop_U', 'global'), ('prop_U', 'random'), ('prop_U', 'inv_U'),
             ('prop_taylor', 'uniform'), ('prop_taylor', 'global'), ('prop_taylor', 'random'),
             ('prop_taylor', 'inv_taylor'), ('greedy', 'uniform'), ('greedy', 'global'), ('global', 'uniform')]
    for phase, key in (('no fine-tuning', 'test0'), ('after 300 fine-tuning steps', 'test_ft')):
        print(f'## {phase}\n')
        for method in METHODS:
            for frac in FRACS:
                print(f'### {method}, keep {int(frac * 100)}% of hidden weights, {phase}\n')
                print('| net | uncompressed | ' + ' | '.join(arms) + ' |')
                print('|---|---|' + '---|' * len(arms))
                accs = {}
                for net in nets:
                    acc = {a: {} for a in arms}
                    for s in seeds_of[net]:
                        for a in ARMS_FIXED + ('greedy',):
                            acc[a][s] = 100 * by[(net, s, method, frac, a, None)][key]
                        rk = [r[key] for kk, r in by.items() if kk[:5] == (net, s, method, frac, 'random')]
                        acc['random'][s] = 100 * float(np.mean(rk))
                    accs[net] = acc
                    unc = np.mean([100 * e3[(net, s)]['test_acc'] for s in seeds_of[net]])
                    print(f'| {net} | {unc:.2f} | ' + ' | '.join(f'{np.mean(list(acc[a].values())):.2f}'
                                                                 for a in arms) + ' |')
                print()
                print('| comparison (points) | ' + ' | '.join(nets) + ' | pooled (per-seed mean over nets) |')
                print('|---|' + '---|' * (len(nets) + 1))
                for (p, b) in comps:
                    cells = []
                    tag = p in ('prop_U', 'prop_taylor') and b in ('uniform', 'global')
                    for net in nets:
                        d = [accs[net][p][s] - accs[net][b][s] for s in seeds_of[net]]
                        c = C.paired_ci(d)
                        summary.setdefault(phase, {}).setdefault(method, {}).setdefault(str(frac), {}) \
                            .setdefault(f'{p}-{b}', {})[net] = {**c, 'verdict': verdict(c)}
                        cells.append(f"{E3.fmt_ci(c, 1, 2)}{' ' + verdict(c) if tag else ''}")
                    pc = C.paired_ci([np.mean([accs[n][p][s] - accs[n][b][s] for n in nets]) for s in common])
                    summary[phase][method][str(frac)][f'{p}-{b}']['pooled'] = {**pc, 'verdict': verdict(pc)}
                    cells.append(f"{E3.fmt_ci(pc, 1, 2)}{' ' + verdict(pc) if tag else ''}")
                    print(f'| {p} - {b} | ' + ' | '.join(cells) + ' |')
                print()
    # kept-budget usage
    print('## Budget actually used (kept / B, mean over seeds and nets)\n')
    print('| method | frac | ' + ' | '.join(arms) + ' |')
    print('|---|---|' + '---|' * len(arms))
    for method in METHODS:
        for frac in FRACS:
            vals = []
            for a in arms:
                xs = [r['kept_frac_of_budget'] for k, r in by.items() if k[2] == method and k[3] == frac and k[4] == a]
                vals.append(f'{np.mean(xs):.3f}')
            print(f'| {method} | {frac} | ' + ' | '.join(vals) + ' |')
    print()
    # typical allocations
    print('## Allocation of the budget across hidden layers (fraction of each layer kept, seed 0)\n')
    for net in nets:
        for method in METHODS:
            for frac in FRACS:
                parts = []
                for a in ('uniform', 'global', 'prop_U', 'prop_taylor', 'inv_U', 'greedy'):
                    r = by[(net, 0, method, frac, a, None)]
                    sh = [E3.mat2d(torch.zeros(*x)).shape for x in e3[(net, 0)]['layer_shapes'][:-1]]
                    fr = [kept(tuple(s), m, n) / (m * n) for s, (m, n) in zip(r['specs'], sh)]
                    parts.append(f"{a}: {[round(x, 2) for x in fr]}")
                print(f'- {net} {method} {frac}: ' + '; '.join(parts))
    print()
    nd = sum(1 for r in by.values() if r.get('ft_diverged'))
    print(f'Fine-tuning runs that diverged (non-finite val loss): {nd} of {len(by)}\n')
    if out_json:
        with open(out_json, 'w') as f:
            json.dump(summary, f, indent=1)
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 2:
        print(__doc__)
        return 2
    mode = argv[1]
    if mode == 'ftlr':
        for net in argv[2:]:
            mode_ftlr(net)
        return 0
    if mode == 'run':
        net = argv[2]
        which = argv[3] if argc > 3 else 'final'
        seeds = E3.TUNE_SEEDS if which == 'tune' else E3.FINAL_SEEDS if which == 'final' else \
            tuple(int(s) for s in which.split(','))
        return mode_run(net, seeds)
    if mode == 'analyze':
        return mode_analyze(argv[2] if argc > 2 else None)
    print('unknown mode', mode)
    return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
