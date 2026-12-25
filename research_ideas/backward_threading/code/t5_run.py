"""T5 (SPEC_T5.md, exploratory): can a loop be trained so that extra passes do no harm?

Usage (from code/):
  t5_run.py unit                                   built-in checks at the level of one step (seconds)
  t5_run.py check --scheme randT|multiT [--variants add,lin,mlp]
        full-length reproduction of T4c's final rows: randT with e forced to 0 for every example
        (protocol check-randT-e0); multiT with read-out weights (1, 0, 0, 0, 0) (protocol check-multiT-w0)
  t5_run.py train --scheme multiT|randT [--variants add,lin,mlp] [--scalarK]
  --smoke  tiny run (40 steps, seeds 0-1, records t5_smoke_*) for a code check; not analysed.

Everything except the training loss is T4c's (t4cd_extrap.py, t3_extrap.py, t3_stack.py, imported, not copied):
- task tcommon.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8); input pi (36) + start (6) + one-hot K-1 (8);
- training stream t3_extrap.batch_fn: gen = Generator().manual_seed(70_000 + s), K uniform on {1, 2, 3}, batch 128;
- val K = 1..3 (90_000 + 100 s + K), test K = 1..8 (80_000 + 100 s + K): t4cd_extrap.Data;
- nets t3_extrap.make_loop at (i, j) = (2, 3): common.MLP(50, [64]*5, 6, seed=s) in tcommon.Looped, alpha0 = 1
  (add), zero path (lin, mlp); each variant at its T4c-picked recipe (read from results/t4cd_extrap.jsonl and
  checked against SPEC_T5); seeds 0-9 trained in one 10-net stack (t3_stack), as T4c's finals; scored with the
  frozen forward (tcommon.Looped).
Schemes (the label is always pi^K(s)):
- multiT: run K + 4 passes; loss = sum over o = 0..4 of w_o x CE(read-out after pass K + o), w_o = 1/5 (layers after
  j applied to each z_(K+o)). Examples with different K: per-example pass counts with masking, as in T3/T4c.
- randT: e uniform on {0..4} per example from Generator().manual_seed(71_000 + s) (a second generator, so the data
  stream is untouched); the example runs K + e passes (t3_stack per-example pass counts, as T4c); loss at the last
  pass only. Training with t3_stack.train_stack, the function T4c used.
- scalarK (exploratory): the input gets K / 8 appended as a 51st number (one-hot kept); d_in = 51.
Rows (append-only, one per (run, K, T) evaluation, plus one 'trace' row per (run, K) and one 'run' row per run):
results/t5_<scheme>.jsonl (train), results/t5_check_<scheme>.jsonl (check), results/t5_unit.jsonl (unit).
Nets: results/t5_nets/t5_<protocol>_<cfg>_s<seed>.pt (state_dict).
"""
import argparse
import os
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_extrap as E
import t4cd_lib as LB
import t4cd_extrap as X4
import t4cd_extra as XH

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = XH.CODE + [os.path.abspath(__file__)]
NETS = os.path.join(T.RESULTS, 't5_nets')
PAIR = X4.PAIR
C0 = X4.C0
VARIANTS = ('add', 'lin', 'mlp')
SPEC_RECIPES = {'add': ('sgd', 0.01, 20000), 'lin': ('sgd', 0.03, 5000), 'mlp': ('sgd', 0.01, 5000)}
N_READ = 5                      # multiT read-outs after passes K, ..., K + 4
E_MAX = 4                       # randT: e uniform on {0, ..., 4}
E_SEED = 71_000
VAL_KS = X4.VAL_KS
TEST_KS = X4.TEST_KS            # 1..8
KBIT = slice(E.N * E.N + E.N, E.N * E.N + E.N + E.KMAX)     # the one-hot K columns (42:50)
SEEDS = list(LB.FINAL)
STEPS_OVERRIDE = None           # smoke tests only
log = E.log


# ----------------------------------------------------------------------------- recipes and inputs

def t4c_recipe(v):
    """The T4c-picked recipe of variant v, read from T4c's final rows; must equal SPEC_T5's statement."""
    rows = [r for r in LB.read('t4cd_extrap') if r.get('protocol') == 'final' and r['variant'] == v
            and 'error' not in r]
    keys = {(r['opt'], r['lr'], r['steps']) for r in rows}
    assert len(keys) == 1 and len(rows) == 10, (v, keys, len(rows))
    rec = keys.pop()
    assert rec == SPEC_RECIPES[v], (v, rec, SPEC_RECIPES[v])
    return rec


def xform(Xin, K, scalar):
    """Append K / 8 as one extra input (scalarK); identity otherwise. K: int or tensor of Xin's leading shape."""
    if not scalar:
        return Xin
    if isinstance(K, int):
        col = torch.full(Xin.shape[:-1] + (1,), K / E.KMAX)
    else:
        col = (K.float() / E.KMAX).unsqueeze(-1)
    return torch.cat([Xin, col], -1)


def batch_fn(seeds, data, scheme, scalar, e_zero=False, stats=None):
    """T4c's stream (t3_extrap.batch_fn with c = 0), plus e for randT from a second generator per seed."""
    base = E.batch_fn(seeds, [C0] * len(seeds), data)
    uniq = sorted(set(seeds))
    pos = [uniq.index(s) for s in seeds]
    egens = {s: torch.Generator().manual_seed(E_SEED + s) for s in uniq}

    def bf(step):
        Xb, y, Tex = base(step)
        Ks = Tex - C0
        if scalar:
            Xb = xform(Xb, Ks, True)
        if scheme == 'randT':
            es = {s: torch.randint(0, E_MAX + 1, (E.BATCH,), generator=egens[s]) for s in uniq}
            e = torch.stack([es[uniq[q]] for q in pos])
            if e_zero:
                e = torch.zeros_like(e)
            Tex = Tex + e
            if stats is not None:
                stats['passes'] += Tex.sum(1).double()
                stats['n'] += Tex.shape[1]
                stats['e_counts'] += torch.stack([torch.bincount(e[g], minlength=E_MAX + 1)
                                                  for g in range(e.shape[0])]).long()
        return Xb, y, Tex
    return bf


# ----------------------------------------------------------------------------- multiT (stacked)

class MultiStack(S.StackMLP):
    """t3_stack.StackMLP with read-outs after passes K + o, o = 0..n_read-1 (per-example K).

    Passes run without freezing z; the read-out for offset o keeps z after pass K + o through the same
    torch.where chain that StackMLP.forward uses for its single read-out (so o = 0 equals StackMLP.forward)."""

    def forward_multi(self, X, Tex, n_read):
        h = X
        for k in range(1, self.i):
            h = self.phi(k, h)
        u = h
        z = u
        Tmax = int(Tex.max()) + n_read - 1
        sel = [None] * n_read
        for t in range(Tmax):
            zn = self.feedback(u, z) if t > 0 else z
            for k in range(self.i, self.j + 1):
                zn = self.phi(k, zn)
            z = zn
            for o in range(n_read):
                if t == 0:
                    sel[o] = z
                else:
                    sel[o] = torch.where((t < Tex + o).unsqueeze(-1), z, sel[o])
        outs = []
        for o in range(n_read):
            h = sel[o]
            for k in range(self.j + 1, self.nh + 1):
                h = self.phi(k, h)
            outs.append(self._aff(self.nh, h))
        return outs


def multi_loss(outs, y, weights, n_out, G):
    """Per-net loss: sum_o w_o x (mean over the batch of CE of read-out o). weights (1, 0, ..) = T4c's loss."""
    lossv = None
    for w, out in zip(weights, outs):
        ce = F.cross_entropy(out.reshape(-1, n_out), y.reshape(-1), reduction='none').view(G, -1).mean(1)
        lossv = w * ce if lossv is None else lossv + w * ce
    return lossv


def train_stack_multi(mods, kinds, lrs, bf, steps, ckpts, on_ckpt, n_out, weights, log=None, log_every=5000):
    """t3_stack.train_stack with the multiT loss (same optimiser, same steps, same checkpoint logic)."""
    St = MultiStack(mods)
    opt = S.MultiOpt(St.params(), kinds, lrs)
    bad = torch.zeros(St.G, dtype=torch.bool)
    t0 = time.time()
    for step in range(1, steps + 1):
        Xb, y, Tex = bf(step)
        outs = St.forward_multi(Xb, Tex, len(weights))
        lossv = multi_loss(outs, y, weights, n_out, St.G)
        bad |= ~torch.isfinite(lossv.detach())
        St.zero_grad()
        lossv.sum().backward()
        opt.step()
        if log is not None and step % log_every == 0:
            log(f'  step {step} loss {[round(float(x), 3) for x in lossv.detach()[:6]]} '
                f'bad {int(bad.sum())} {time.time() - t0:.0f}s')
        if step in ckpts:
            St.write_back()
            on_ckpt(step, St, bad.clone(), time.time() - t0)
    return St


# ----------------------------------------------------------------------------- evaluation (frozen forward)

@torch.no_grad()
def stack_check(St, mods, metas, data, scalar):
    """max |stacked - frozen| on 64 val examples per K <= 3: at T = K (as T4c) and at T = K + 4 (long)."""
    worst, worst_long = 0.0, 0.0
    for K in VAL_KS:
        Xs = torch.stack([xform(data(mt['seed'])['val'][K][0][:64], K, scalar) for mt in metas])
        tex = torch.full((len(metas), 64), K + C0)
        outs = [St.forward(Xs, tex), St.forward(Xs, tex + E_MAX)]
        for g, m in enumerate(mods):
            for which, TT in ((0, K + C0), (1, K + C0 + E_MAX)):
                ref = m(Xs[g], T=TT)
                if not (torch.isfinite(ref).all() and torch.isfinite(outs[which][g]).all()):
                    return float('nan'), float('nan')
                dd = float((outs[which][g] - ref).abs().max())
                if which == 0:
                    worst = max(worst, dd)
                else:
                    worst_long = max(worst_long, dd)
        if isinstance(St, MultiStack):
            mo = St.forward_multi(Xs, tex, N_READ)
            for g, m in enumerate(mods):
                for o in range(N_READ):
                    ref = m(Xs[g], T=K + C0 + o)
                    if not (torch.isfinite(ref).all() and torch.isfinite(mo[o][g]).all()):
                        return float('nan'), float('nan')
                    worst_long = max(worst_long, float((mo[o][g] - ref).abs().max()))
    return worst, worst_long


@torch.no_grad()
def evaluate(m, d, scalar):
    """Run-level dict (val, noKbit) and lists of eval rows (K, T) and trace rows (K)."""
    run, evals, traces = {}, [], []
    vals = []
    for K in VAL_KS:
        Xv, yv = d['val'][K]
        a, _, fin = S.score(E.AtT(m, K + C0), xform(Xv, K, scalar), yv, E.N, S.majority_rate(yv))
        run[f'val_K{K}'] = a
        run[f'val_count_K{K}'] = LB.count(a, len(yv))
        run[f'val_finite_K{K}'] = fin
        vals.append(a)
    run['val'] = float(np.mean(vals))
    run['val_count'] = sum(run[f'val_count_K{K}'] for K in VAL_KS)
    for K in TEST_KS:
        Xt, yt = d['test'][K]
        Xi = xform(Xt, K, scalar)
        maj = S.majority_rate(yt)
        pi, s0 = XH.decode(Xt)
        walk = XH.walk(pi, s0, K + C0 + E_MAX)
        assert torch.equal(walk[K - 1], yt)
        for TT in range(max(1, K + C0 - 1), K + C0 + E_MAX + 1):
            a, _, fin = S.score(E.AtT(m, TT), Xi, yt, E.N, maj)
            pred = m(Xi, T=TT).argmax(-1)
            evals.append(dict(kind='eval', K=K, T=TT, off=TT - K, test_acc=a, test_finite=fin, majority=maj,
                              agree_hop=float((pred == walk[TT - 1]).float().mean()),
                              base_rate=float((walk[TT - 1] == yt).float().mean()),
                              n_test=len(yt), macs=m.macs(TT)))
        ratios, norms, excl, fin2 = X4.pass_trace(m, Xi, K + C0 + E_MAX + 1)
        traces.append(dict(kind='trace', K=K, pchange=ratios, znorm=norms, pchange_excluded=excl,
                           trace_finite=fin2))
        if K > max(VAL_KS):
            X0 = Xi.clone()
            X0[:, KBIT] = 0.0
            run[f'test_K{K}_noKbit'] = S.score(E.AtT(m, K + C0), X0, yt, E.N, maj)[0]
    return run, evals, traces


def train_macs_per_example(m, scheme, mean_T):
    """Forward MACs per training example (as T4c: the mean over training K of the per-example cost)."""
    lay = m.base.layers
    post_out = sum(lay[k - 1].in_features * lay[k - 1].out_features for k in range(m.j + 1, len(lay) + 1))
    if scheme == 'multiT':
        return float(np.mean([m.macs(K + C0 + E_MAX) + E_MAX * post_out for K in VAL_KS]))
    if scheme == 'randT':
        return float(m.macs(1) + (mean_T - 1) * (m.macs(2) - m.macs(1)))     # macs is affine in T
    return float(np.mean([m.macs(K + C0) for K in VAL_KS]))


# ----------------------------------------------------------------------------- runs

def meta(protocol, scheme, v, scalar, o, lr, st, s, d_in, weights=None, e_zero=False):
    i, j = PAIR
    return dict(item='t5', protocol=protocol, scheme=scheme, input='onehot+scalarK' if scalar else 'onehot',
                arm='ex-loop', cfg=X4.cfg_of(v, i, j), variant=v, i=i, j=j, c=C0, p=S.p_of(v), depth=E.L,
                width=E.W, d_in=d_in, alpha0=1.0 if v == 'add' else None, opt=o, lr=lr, steps_planned=st,
                seed=s, stream_seed=70_000 + s, batch=E.BATCH,
                e_seed=(E_SEED + s) if scheme == 'randT' else None, e_max=E_MAX if scheme == 'randT' else None,
                e_forced_zero=bool(e_zero) if scheme == 'randT' else None,
                readout_offsets=list(range(N_READ)) if scheme == 'multiT' else None,
                readout_weights=list(weights) if scheme == 'multiT' else None)


def run_variant(rec, data, protocol, scheme, v, scalar, weights=None, e_zero=False, save=True):
    o, lr, st = t4c_recipe(v)
    if STEPS_OVERRIDE is not None:
        st = STEPS_OVERRIDE
    i, j = PAIR
    d_in = data(0)['P']['d_in'] + (1 if scalar else 0)
    done = {(r['cfg'], r['input'], r['seed']) for r in LB.read(rec.name) if r.get('protocol') == protocol
            and r.get('kind') == 'run' and 'error' not in r}
    cfg = X4.cfg_of(v, i, j)
    seeds = [s for s in SEEDS if (cfg, 'onehot+scalarK' if scalar else 'onehot', s) not in done]
    if not seeds:
        log(f'{protocol} {cfg} scalarK={scalar}: already run')
        return
    if len(seeds) != len(SEEDS):
        log(f'WARNING {protocol} {cfg}: partial set of seeds done; rerunning {seeds} in a smaller stack')
    metas = [meta(protocol, scheme, v, scalar, o, lr, st, s, d_in, weights, e_zero) for s in seeds]
    mods = [E.make_loop(v, i, j, 3 + C0, s, d_in) for s in seeds]
    stats = dict(passes=torch.zeros(len(seeds), dtype=torch.float64), n=0,
                 e_counts=torch.zeros(len(seeds), E_MAX + 1, dtype=torch.long))
    bf = batch_fn(seeds, data, scheme, scalar, e_zero=e_zero, stats=stats)
    log(f'{protocol} {cfg} scheme={scheme} scalarK={scalar} recipe {o} {lr} {st} seeds {seeds} '
        f'weights={weights} e_zero={e_zero}')

    def on_ckpt(step, St, bad, el):
        md, md_long = stack_check(St, mods, metas, data, scalar)
        for g, (mt, m) in enumerate(zip(metas, mods)):
            m.eval()
            runv, evals, traces = evaluate(m, data(mt['seed']), scalar)
            diverged = bool(bad[g]) or not all(runv[f'val_finite_K{K}'] for K in VAL_KS)
            mean_T = float(stats['passes'][g] / stats['n']) if stats['n'] else None
            if scheme == 'multiT':
                mean_T = None
            tm = train_macs_per_example(m, scheme, mean_T if mean_T is not None else 0.0)
            common = dict(mt, steps=step, params=S.n_params(m),
                          path_params=sum(p.numel() for p in m.path_parameters()), diverged=diverged)
            fn = None
            if save:
                os.makedirs(NETS, exist_ok=True)
                fn = f"t5_{mt['protocol']}_{'sk_' if scalar else ''}{mt['cfg']}_s{mt['seed']}.pt"
                torch.save(m.state_dict(), os.path.join(NETS, fn))
            for r in evals:
                rec.write(**dict(common, **r))
            for r in traces:
                rec.write(**dict(common, **r))
            row = dict(common, kind='run', check_maxdiff=md, check_maxdiff_long=md_long, elapsed_s=round(el, 1),
                       train_macs_per_example=tm, train_macs=3 * tm * E.BATCH * step, train_mean_T=mean_T,
                       e_counts=stats['e_counts'][g].tolist() if scheme == 'randT' else None, net_file=fn,
                       **X4.path_sizes(m), **runv)
            rec.write(**row)
    t0 = time.time()
    try:
        if scheme == 'multiT':
            train_stack_multi(mods, [o] * len(mods), [lr] * len(mods), bf, st, {st}, on_ckpt, E.N, weights,
                              log=log, log_every=5000)
        else:
            S.train_stack(mods, [o] * len(mods), [lr] * len(mods), bf, st, {st}, on_ckpt, E.N, log=log,
                          log_every=5000)
    except Exception as e:
        log('ERROR ' + repr(e))
        traceback.print_exc()
        for mt in metas:
            rec.write(**dict(mt, kind='run', steps=st, error=repr(e)))
        return
    log(f'{protocol} {cfg} scalarK={scalar} done in {time.time() - t0:.0f}s')


class Rec(T.Recorder):
    def __init__(self, name):
        super().__init__(name, CODE)
        self.name = name


# ----------------------------------------------------------------------------- unit checks

def unit(data, rec):
    """One-step checks that the T5 schemes differ from T4c only in the loss. Every check is recorded."""
    i, j = PAIR
    ok_all = True

    def put(name, passed, **kw):
        nonlocal ok_all
        ok_all &= bool(passed)
        rec.write(kind='unit', name=name, passed=bool(passed), **kw)
        log(f"unit {'ok    ' if passed else 'FAILED'} {name} {kw}")

    d_in = data(0)['P']['d_in']
    for v in VARIANTS:
        # T4c's trained final nets (at init the lin / mlp paths are zero, so every pass would give the same z)
        mods = []
        for s in SEEDS:
            m = E.make_loop(v, i, j, 3 + C0, s, d_in)
            m.load_state_dict(torch.load(os.path.join(X4.NETS, f't4c_final_{X4.cfg_of(v, i, j)}_s{s}.pt'),
                                         weights_only=True))
            mods.append(m)
        St = MultiStack(mods)
        ref = E.batch_fn(SEEDS, [C0] * len(SEEDS), data)
        bf = batch_fn(SEEDS, data, 'multiT', False)
        for step in range(1, 4):
            Xr, yr, Tr = ref(step)
            Xb, yb, Tb = bf(step)
            put(f'{v} multiT batch {step} equals T4c batch', torch.equal(Xr, Xb) and torch.equal(yr, yb)
                and torch.equal(Tr, Tb))
            out4 = St.forward(Xb, Tb)
            outs = St.forward_multi(Xb, Tb, N_READ)
            put(f'{v} multiT read-out o=0 equals T4c forward (bit)', torch.equal(out4, outs[0]))
            with torch.no_grad():
                worst = 0.0
                for g, m in enumerate(mods):
                    for K in VAL_KS:
                        idx = Tb[g] == K
                        for o in range(N_READ):
                            worst = max(worst, float((m(Xb[g][idx], T=K + o) - outs[o][g][idx]).abs().max()))
            put(f'{v} multiT read-outs equal the frozen forward at T = K + o, grouped by K', worst < 1e-4,
                maxdiff=worst)
            for o in range(1, N_READ):
                oo = St.forward(Xb, Tb + o)
                put(f'{v} multiT read-out o={o} equals StackMLP.forward at T = K + {o}',
                    float((oo - outs[o]).abs().max()) < 1e-4, maxdiff=float((oo - outs[o]).abs().max()),
                    bit_equal=bool(torch.equal(oo, outs[o])))
            # loss and gradient with weights (1, 0, 0, 0, 0) equal T4c's
            l4 = F.cross_entropy(out4.reshape(-1, E.N), yb.reshape(-1), reduction='none').view(St.G, -1).mean(1)
            St.zero_grad()
            l4.sum().backward()
            g4 = [p.grad.clone() for p in St.params()]
            lm = multi_loss(St.forward_multi(Xb, Tb, N_READ), yb, (1.0, 0.0, 0.0, 0.0, 0.0), E.N, St.G)
            St.zero_grad()
            lm.sum().backward()
            gm = [p.grad.clone() for p in St.params()]
            put(f'{v} loss with weights (1,0,0,0,0) equals T4c loss (bit)', torch.equal(l4.detach(), lm.detach()))
            put(f'{v} gradient with weights (1,0,0,0,0) equals T4c gradient (bit)',
                all(torch.equal(a, b) for a, b in zip(g4, gm)),
                maxdiff=max(float((a - b).abs().max()) for a, b in zip(g4, gm)))
            lm5 = multi_loss(St.forward_multi(Xb, Tb, N_READ), yb, (0.2,) * N_READ, E.N, St.G)
            put(f'{v} multiT loss differs from T4c loss', not torch.equal(l4.detach(), lm5.detach()),
                t4c=[round(float(x), 5) for x in l4.detach()[:3]], multiT=[round(float(x), 5) for x in lm5.detach()[:3]])
            St.zero_grad()
        # randT: e = 0 gives T4c's batches and T4c's loss; e drawn leaves X, y untouched
        ref = E.batch_fn(SEEDS, [C0] * len(SEEDS), data)
        b0 = batch_fn(SEEDS, data, 'randT', False, e_zero=True)
        be = batch_fn(SEEDS, data, 'randT', False)
        St2 = S.StackMLP(mods)
        n_eq, n_xy, e_all = 0, 0, []
        for step in range(1, 201):
            Xr, yr, Tr = ref(step)
            X0, y0, T0 = b0(step)
            Xe, ye, Te = be(step)
            n_eq += torch.equal(Xr, X0) and torch.equal(yr, y0) and torch.equal(Tr, T0)
            n_xy += torch.equal(Xr, Xe) and torch.equal(yr, ye)
            e_all.append(Te - Tr)
            if step <= 3:
                la = F.cross_entropy(St2.forward(Xr, Tr).reshape(-1, E.N), yr.reshape(-1),
                                     reduction='none').view(St2.G, -1).mean(1)
                lb = F.cross_entropy(St2.forward(X0, T0).reshape(-1, E.N), y0.reshape(-1),
                                     reduction='none').view(St2.G, -1).mean(1)
                put(f'{v} randT e=0 loss equals T4c loss (bit), step {step}', torch.equal(la, lb))
        e_all = torch.stack(e_all)
        put(f'{v} randT e=0 batches equal T4c batches (200 steps)', n_eq == 200, n_equal=int(n_eq))
        put(f'{v} randT drawn e leaves X and y equal to T4c (200 steps)', n_xy == 200, n_equal=int(n_xy))
        cnt = torch.bincount(e_all.flatten(), minlength=E_MAX + 1).tolist()
        put(f'{v} randT e in {{0..4}}, about uniform', int(e_all.min()) == 0 and int(e_all.max()) == E_MAX
            and min(cnt) > 0.18 * sum(cnt), e_counts=cnt)
        # e for seed s does not depend on the stack (same e for the last seed alone and inside the stack)
        sc = SEEDS[-1]
        b3 = batch_fn([sc], data, 'randT', False)
        be2 = batch_fn(SEEDS, data, 'randT', False)
        same = all(torch.equal(b3(st)[2][0], be2(st)[2][SEEDS.index(sc)]) for st in range(1, 21))
        put(f'{v} randT e of seed {sc} is the same alone and in the stack (20 steps)', same)
    # scalarK input: first 50 columns are T4c's batch, column 51 is K / 8
    ref = E.batch_fn(SEEDS, [C0] * len(SEEDS), data)
    bs = batch_fn(SEEDS, data, 'multiT', True)
    Xr, yr, Tr = ref(1)
    Xs, ys, Ts = bs(1)
    put('scalarK batch = T4c batch + K/8 column', torch.equal(Xs[..., :-1], Xr) and torch.equal(ys, yr)
        and torch.equal(Xs[..., -1], Tr.float() / 8))
    Xv = data(0)['test'][5][0]
    put('scalarK test input = T4c test input + 5/8', torch.equal(xform(Xv, 5, True)[:, :-1], Xv)
        and bool((xform(Xv, 5, True)[:, -1] == 0.625).all()))
    put('recipes read from T4c equal SPEC_T5', all(t4c_recipe(v) == SPEC_RECIPES[v] for v in VARIANTS))
    return ok_all


# ----------------------------------------------------------------------------- main

def main(argc: int, *argv: str) -> int:
    global SEEDS, STEPS_OVERRIDE, NETS
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['unit', 'check', 'train'])
    ap.add_argument('--scheme', choices=['multiT', 'randT'])
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--scalarK', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    data = X4.Data()
    pre = 't5_smoke_' if a.smoke else 't5_'
    if a.smoke:
        SEEDS, STEPS_OVERRIDE, NETS = [0, 1], 40, os.path.join(NETS, 'smoke')
    variants = a.variants.split(',')
    if a.mode == 'unit':
        ok = unit(data, Rec(pre + 'unit'))
        log(f'unit checks: {"all passed" if ok else "SOME FAILED"}')
        return 0 if ok else 2
    if a.scheme is None:
        raise SystemExit('--scheme is required')
    if a.mode == 'check':
        rec = Rec(f'{pre}check_{a.scheme}')
        for v in variants:
            if a.scheme == 'randT':
                run_variant(rec, data, 'check-randT-e0', 'randT', v, False, e_zero=True, save=False)
            else:
                run_variant(rec, data, 'check-multiT-w0', 'multiT', v, False, weights=(1.0, 0.0, 0.0, 0.0, 0.0),
                            save=False)
    else:
        rec = Rec(f'{pre}{a.scheme}')
        protocol = ('scalarK-' if a.scalarK else '') + a.scheme
        for v in variants:
            run_variant(rec, data, protocol, a.scheme, v, a.scalarK,
                        weights=(1.0 / N_READ,) * N_READ if a.scheme == 'multiT' else None)
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
