"""T3 item 3 (SPEC.md section T3.3, exploratory): a small CNN on digits10 (1 x 8 x 8), seeds 0-4.

Usage (from code/):  t3_cnn.py check | base | zs | ft | sc | all   [--rec t3_cnn] [--smoke]

Model: 4 conv layers 3 x 3, 16 channels, padding 1, ReLU; global average pooling; linear 16 -> 10.
Init like common.MLP: He-uniform (bound sqrt(6 / fan_in)) from torch.Generator().manual_seed(seed), zero
biases. Thread (i, j), 2 <= i < j <= 4 (conv layers), as tcommon.Looped: pass t >= 2 feeds conv layer i
with rep: z; add: u + alpha z; lin: u + F z (F a 1 x 1 convolution 16 -> 16 without bias, zero init, or
He-uniform for the random zero-shot path). Training: SGD momentum 0.9, batch 64, cross-entropy.
Streams: base and from-scratch nets C.Batches(n, 64, s); fine-tuning C.Batches(n, 64, 1000 + s) (as T1).
Parts:
  base  recipe lr {0.01, 0.03, 0.1} x steps {2000, 4000} picked on val (tuning seeds 100-102)
  zs    zero-shot loops on the trained bases: rep, add (alpha 1) x 3 pairs x T {2, 3, 4, 8}; lin with a
        random frozen path x 3 pairs x T {2, 3}; val, test and the fixed-point ratio |z2 - z1| / |z1|
  ft    ft-loop (rep, add alpha0 0, lin zero x pairs x T_train {2, 3}; stage 1 lr 0.01 / 2000 steps;
        stage 2 lr {0.003, 0.01, 0.03} x {1000, 2000}) vs ft-noloop (same stage-2 grid)
  sc    sc-loop from scratch (rep, add alpha0 1, lin zero x pairs x T {2, 3, 4}; stage 1 at the base
        recipe; stage 2 lr {0.01, 0.03, 0.1} x {2000, 4000}) vs sc-plain-param: the same CNN for
        rep / add, one more conv layer (1 x 1, 16 -> 16, 272 parameters vs the 256 of F) for lin.
Training runs G nets at once with an unfold + batched-matmul convolution (StackCNN); the reference
modules (nn.Conv2d) are scored with their own forward; `check_maxdiff` = max |stacked - reference|.
"""
import argparse
import copy
import math
import os
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import tcommon as T
from tcommon import C
import t3_stack as S

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = [os.path.join(HERE, 'tcommon.py'), os.path.join(T.PG_CODE, 'common.py'),
        os.path.join(HERE, 't3_stack.py'), os.path.abspath(__file__)]
REC = 't3_cnn'
NETS = os.path.join(T.RESULTS, 't3_cnn_nets')
TUNE = [100, 101, 102]
FINAL = [0, 1, 2, 3, 4]
CH, BS, NOUT = 16, 64, 10
PAIRS = [(2, 3), (2, 4), (3, 4)]
BASE_LRS, BASE_STEPS = [0.01, 0.03, 0.1], [2000, 4000]
FT_S1 = (0.01, 2000)
FT_LRS, FT_STEPS = [0.003, 0.01, 0.03], [1000, 2000]
SC_LRS, SC_STEPS = [0.01, 0.03, 0.1], [2000, 4000]
ZS_T = (2, 3, 4, 8)
ZS_T_LIN = (2, 3)


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


# ----------------------------------------------------------------------------- reference modules

def _he_(mod, g):
    fan_in = mod.weight[0].numel()
    bound = math.sqrt(6.0 / fan_in)
    with torch.no_grad():
        mod.weight.uniform_(-bound, bound, generator=g)
        if mod.bias is not None:
            mod.bias.zero_()


class CNN(nn.Module):
    """layers[k-1] = conv layer k (k = 1..4, then n_extra 1 x 1 conv layers); layers[-1] = linear."""

    def __init__(self, seed=0, n_extra=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        convs = [nn.Conv2d(1, CH, 3, padding=1)] + [nn.Conv2d(CH, CH, 3, padding=1) for _ in range(3)]
        convs += [nn.Conv2d(CH, CH, 1) for _ in range(n_extra)]
        self.layers = nn.ModuleList(convs + [nn.Linear(CH, NOUT)])
        for m in self.layers:
            _he_(m, g)

    def forward(self, x):
        h = x.view(-1, 1, 8, 8)
        for conv in self.layers[:-1]:
            h = F.relu(conv(h))
        return self.layers[-1](h.mean((2, 3)))


def n_conv(base):
    return len(base.layers) - 1


def cphi(base, k, h):
    return F.relu(base.layers[k - 1](h))


class LoopCNN(nn.Module):
    """tcommon.Looped for the CNN: conv layer j's output threaded back into conv layer i's input."""

    def __init__(self, base, i, j, TT, variant, path_init='zero', alpha0=None, seed=0):
        super().__init__()
        assert 2 <= i < j <= 4 and variant in ('rep', 'add', 'lin') and TT >= 1
        self.base, self.i, self.j, self.T, self.variant, self.path_init = base, i, j, TT, variant, path_init
        g = torch.Generator().manual_seed(1_000_003 + seed)
        if variant == 'add':
            a0 = (0.0 if path_init == 'zero' else 1.0) if alpha0 is None else float(alpha0)
            self.alpha = nn.Parameter(torch.tensor(a0))
        elif variant == 'lin':
            self.Fp = nn.Conv2d(CH, CH, 1, bias=False)
            if path_init == 'zero':
                nn.init.zeros_(self.Fp.weight)
            else:
                _he_(self.Fp, g)

    def path_parameters(self):
        if self.variant == 'add':
            return [self.alpha]
        if self.variant == 'lin':
            return [self.Fp.weight]
        return []

    def feedback(self, u, z):
        if self.variant == 'rep':
            return z
        if self.variant == 'add':
            return u + self.alpha * z
        return u + self.Fp(z)

    def forward(self, x, T=None, trace=False):
        TT = self.T if T is None else T
        base = self.base
        h = x.view(-1, 1, 8, 8)
        for k in range(1, self.i):
            h = cphi(base, k, h)
        u = h
        z = u
        zs = []
        for t in range(TT):
            if t > 0:
                z = self.feedback(u, z)
            for k in range(self.i, self.j + 1):
                z = cphi(base, k, z)
            if trace:
                zs.append(z)
        h = z
        for k in range(self.j + 1, n_conv(base) + 1):
            h = cphi(base, k, h)
        out = base.layers[-1](h.mean((2, 3)))
        return (out, zs) if trace else out

    def macs(self, T=None):
        TT = self.T if T is None else T
        lm = [layer_macs(l) for l in self.base.layers]
        pre = sum(lm[:self.i - 1])
        blk = sum(lm[self.i - 1:self.j])
        post = sum(lm[self.j:])        # remaining convs and the linear layer
        path = 64 * CH * CH if self.variant == 'lin' else 0
        return pre + TT * blk + (TT - 1) * path + post


def layer_macs(l):
    if isinstance(l, nn.Conv2d):
        return 64 * l.in_channels * l.out_channels * l.kernel_size[0] * l.kernel_size[1]
    return l.in_features * l.out_features


def macs_of(m):
    return m.macs() if isinstance(m, LoopCNN) else sum(layer_macs(l) for l in m.layers)


# ----------------------------------------------------------------------------- stacked training

def _st(ts):
    return torch.stack([t.detach() for t in ts]).clone().requires_grad_(True)


class StackCNN:
    """G CNN / LoopCNN nets of identical structure, channels-last, conv = unfold + baddbmm."""

    def __init__(self, mods):
        self.mods, self.G = mods, len(mods)
        self.looped = isinstance(mods[0], LoopCNN)
        bases = [m.base if self.looped else m for m in mods]
        self.nc = n_conv(bases[0])
        self.ks = [bases[0].layers[k].kernel_size[0] for k in range(self.nc)]
        self.W, self.b = [], []
        for k in range(self.nc):
            self.W.append(_st([b.layers[k].weight.permute(2, 3, 1, 0).reshape(-1, b.layers[k].out_channels)
                               for b in bases]))
            self.b.append(_st([b.layers[k].bias.view(1, -1) for b in bases]))
        self.Wfc = _st([b.layers[-1].weight.t() for b in bases])
        self.bfc = _st([b.layers[-1].bias.view(1, -1) for b in bases])
        self.path = {}
        if self.looped:
            m0 = mods[0]
            for m in mods:
                assert (m.i, m.j, m.T, m.variant) == (m0.i, m0.j, m0.T, m0.variant)
            self.i, self.j, self.T, self.variant = m0.i, m0.j, m0.T, m0.variant
            if self.variant == 'add':
                self.path['alpha'] = _st([m.alpha for m in mods])
            elif self.variant == 'lin':
                self.path['Fp'] = _st([m.Fp.weight[:, :, 0, 0].t() for m in mods])

    def params(self):
        return self.W + self.b + [self.Wfc, self.bfc] + list(self.path.values())

    def zero_grad(self):
        for p in self.params():
            p.grad = None

    def conv(self, k, h):
        """conv layer k (1-based) + ReLU on h (G, B, 8, 8, C)."""
        G, B = h.shape[0], h.shape[1]
        W, b = self.W[k - 1], self.b[k - 1]
        if self.ks[k - 1] == 3:
            hp = F.pad(h, (0, 0, 1, 1, 1, 1))
            p = hp.unfold(2, 3, 1).unfold(3, 3, 1).permute(0, 1, 2, 3, 5, 6, 4).reshape(G, B * 64, -1)
        else:
            p = h.reshape(G, B * 64, -1)
        return F.relu(torch.baddbmm(b, p, W)).view(G, B, 8, 8, -1)

    def feedback(self, u, z):
        if self.variant == 'rep':
            return z
        if self.variant == 'add':
            return u + self.path['alpha'].view(-1, 1, 1, 1, 1) * z
        G, B = z.shape[0], z.shape[1]
        return u + torch.bmm(z.reshape(G, B * 64, CH), self.path['Fp']).view(G, B, 8, 8, CH)

    def forward(self, X):
        """X: (G, B, 64) flattened 8 x 8 images -> logits (G, B, 10)."""
        G, B = X.shape[0], X.shape[1]
        h = X.view(G, B, 8, 8, 1)
        if not self.looped:
            for k in range(1, self.nc + 1):
                h = self.conv(k, h)
        else:
            for k in range(1, self.i):
                h = self.conv(k, h)
            u = h
            z = u
            for t in range(self.T):
                if t > 0:
                    z = self.feedback(u, z)
                for k in range(self.i, self.j + 1):
                    z = self.conv(k, z)
            h = z
            for k in range(self.j + 1, self.nc + 1):
                h = self.conv(k, h)
        return torch.baddbmm(self.bfc, h.mean((2, 3)), self.Wfc)

    @torch.no_grad()
    def write_back(self):
        for g, m in enumerate(self.mods):
            base = m.base if self.looped else m
            for k in range(self.nc):
                lay = base.layers[k]
                kh, kw = lay.kernel_size
                lay.weight.copy_(self.W[k][g].view(kh, kw, lay.in_channels, lay.out_channels).permute(3, 2, 0, 1))
                lay.bias.copy_(self.b[k][g].view(-1))
            base.layers[-1].weight.copy_(self.Wfc[g].t())
            base.layers[-1].bias.copy_(self.bfc[g].view(-1))
            if self.looped and self.variant == 'add':
                m.alpha.copy_(self.path['alpha'][g])
            if self.looped and self.variant == 'lin':
                m.Fp.weight.copy_(self.path['Fp'][g].t().reshape(CH, CH, 1, 1))

    @torch.no_grad()
    def max_diff(self, Xs):
        out = self.forward(torch.stack(Xs))
        worst = 0.0
        for g, m in enumerate(self.mods):
            ref = m(Xs[g])
            if not (torch.isfinite(ref).all() and torch.isfinite(out[g]).all()):
                return float('nan')
            worst = max(worst, float((out[g] - ref).abs().max()))
        return worst


class Digits:
    def __init__(self):
        self.c = {}

    def __call__(self, s):
        if s not in self.c:
            self.c[s] = C.task_digits10(s)
        return self.c[s]


def train_cnn(mods, lrs, streams, digits, steps, ckpts, on_ckpt):
    """SGD momentum 0.9 for every net; streams[g] = (data seed, Batches seed)."""
    St = StackCNN(mods)
    opt = S.MultiOpt(St.params(), ['sgd'] * len(mods), lrs)
    uniq = sorted(set(streams))
    bat = {k: C.Batches(len(digits(k[0])['Xtr']), BS, k[1]) for k in uniq}
    pos = [uniq.index(k) for k in streams]
    bad = torch.zeros(St.G, dtype=torch.bool)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = {k: next(bat[k]) for k in uniq}
        Xs = [digits(k[0])['Xtr'][idx[k]] for k in uniq]
        ys = [digits(k[0])['ytr'][idx[k]] for k in uniq]
        X = torch.stack([Xs[q] for q in pos])
        y = torch.stack([ys[q] for q in pos])
        out = St.forward(X)
        lossv = F.cross_entropy(out.reshape(-1, NOUT), y.reshape(-1), reduction='none').view(St.G, -1).mean(1)
        bad |= ~torch.isfinite(lossv.detach())
        St.zero_grad()
        lossv.sum().backward()
        opt.step()
        if step in ckpts:
            St.write_back()
            md = St.max_diff([digits(k[0])['Xva'][:128] for k in streams])
            on_ckpt(step, bad.clone(), md, time.time() - t0)
    return St


def scores(m, d, read_test):
    row = {}
    va, vl, fin = S.score(m, d['Xva'], d['yva'], NOUT, 0.1)
    row.update(val=va, val_loss=vl, finite=fin)
    if read_test:
        te, tl, fin2 = S.score(m, d['Xte'], d['yte'], NOUT, 0.1)
        row.update(test=te, test_loss=tl, finite_test=fin2)
    return row


def run(rec, metas, mods, lrs, streams, digits, steps, ckpts, read_test, save=None):
    def on_ckpt(step, bad, md, el):
        for g, (mt, m) in enumerate(zip(metas, mods)):
            row = dict(mt, steps=step, from_checkpoint=(step != steps), check_maxdiff=md, batch=BS,
                       elapsed_s=round(el, 1), params=C.n_params(m), macs=macs_of(m),
                       train_macs=3 * macs_of(m) * BS * step)
            row.update(scores(m, digits(mt['seed']), read_test and step == steps))
            row['diverged'] = bool(bad[g]) or not row['finite']
            rec.write(**row)
            if save is not None:
                save(step, mt, m)
    try:
        train_cnn(mods, lrs, streams, digits, steps, set(ckpts), on_ckpt)
        return True
    except Exception as e:
        log('ERROR ' + repr(e))
        traceback.print_exc()
        for mt in metas:
            rec.write(**dict(mt, steps=steps, error=repr(e)))
        return False


def rows(stage=None):
    path = os.path.join(T.RESULTS, f'{REC}.jsonl')
    if not os.path.exists(path):
        return []
    return [r for r in T.read_jsonl(REC) if (stage is None or r.get('stage') == stage) and 'error' not in r]


def pick(rs, keyf, need, cost):
    """Max mean val over TUNE per key; ties -> lower cost(key). need: list of keys that must be complete."""
    by = {}
    for r in rs:
        by.setdefault(keyf(r), {})[r['seed']] = r['val']
    cand = []
    for n, k in enumerate(need):
        d = by.get(k, {})
        if len(d) < len(TUNE):
            raise RuntimeError(f'incomplete selection data for {k}')
        cand.append((np.mean([d[s] for s in TUNE]), -cost(k), -n, k))
    cand.sort(reverse=True)
    return cand[0][3], float(cand[0][0])


# ----------------------------------------------------------------------------- checks

def check():
    torch.manual_seed(0)
    x = torch.randn(32, 64)
    ok = True

    def chk(c, msg):
        nonlocal ok
        print(('ok ' if c else 'FAIL ') + msg, flush=True)
        ok = ok and c
    base = CNN(seed=3)
    with torch.no_grad():                      # non-zero biases so the check is not trivial
        for l in base.layers:
            l.bias.uniform_(-0.1, 0.1)
    y0 = base(x)
    for (i, j) in PAIRS:
        for v in ('rep', 'add', 'lin'):
            for init in ('zero', 'random'):
                m = LoopCNN(base, i, j, 1, v, path_init=init, alpha0=1.0 if v == 'add' else None)
                chk(float((m(x) - y0).abs().max()) < 1e-6, f'T=1 equals base ({v}, {init}, {i},{j})')
        for v in ('lin', 'add'):
            m = LoopCNN(base, i, j, 3, v, path_init='zero')
            chk(float((m(x) - y0).abs().max()) < 1e-6, f'zero-init {v} loop equals base at T=3 ({i},{j})')
        m = LoopCNN(base, i, j, 3, 'lin', path_init='random')
        chk(float((m(x) - y0).abs().max()) > 1e-3, f'random lin loop changes the function at T=3 ({i},{j})')
    # stacked unfold conv == nn.Conv2d reference (forward), several structures
    for mk in (lambda s: CNN(seed=s), lambda s: CNN(seed=s, n_extra=1),
               lambda s: LoopCNN(CNN(seed=s), 2, 4, 3, 'rep'),
               lambda s: LoopCNN(CNN(seed=s), 2, 3, 2, 'add', alpha0=0.7),
               lambda s: LoopCNN(CNN(seed=s), 3, 4, 4, 'lin', path_init='random', seed=s)):
        mods = [mk(s) for s in range(3)]
        St = StackCNN(mods)
        chk(St.max_diff([x, x * 0.5, -x]) < 1e-4, f'stacked forward == reference {type(mods[0]).__name__}')
    # stacked training == per-net torch.optim.SGD
    d = C.task_digits10(0)
    dig = lambda s: d
    for mk in (lambda: CNN(seed=1), lambda: LoopCNN(CNN(seed=1), 2, 4, 2, 'lin', path_init='random', seed=1),
               lambda: LoopCNN(CNN(seed=1), 2, 3, 3, 'add', alpha0=1.0)):
        # (a) one-step gradients of the stacked net == autograd of the reference module
        m1 = mk()
        St1 = StackCNN([m1])
        b0 = torch.arange(BS)
        F.cross_entropy(St1.forward(d['Xtr'][b0][None])[0], d['ytr'][b0]).backward()
        F.cross_entropy(m1(d['Xtr'][b0]), d['ytr'][b0]).backward()
        gd = 0.0
        base1 = m1.base if isinstance(m1, LoopCNN) else m1
        for k in range(n_conv(base1)):
            lay = base1.layers[k]
            gref = lay.weight.grad.permute(2, 3, 1, 0).reshape(-1, lay.out_channels)
            gd = max(gd, float((St1.W[k].grad[0] - gref).abs().max()) / float(gref.abs().max()))
        chk(gd < 1e-4, f'one-step gradient == reference {type(m1).__name__} (rel {gd:.1e})')
        # (b) 10 SGD steps == torch.optim.SGD (longer runs drift apart through ReLU kink flips of
        # float rounding size: a float64 test showed 2e-9 -> 4e-6 in one step at step 29)
        mods = [mk() for _ in range(2)]
        refs = [copy.deepcopy(m) for m in mods]
        lrs = [0.01, 0.03]
        train_cnn(mods, lrs, [(0, 7), (0, 7)], dig, 10, {10}, lambda *a: None)
        worst = 0.0
        for lr, r, m in zip(lrs, refs, mods):
            opt = torch.optim.SGD(r.parameters(), lr=lr, momentum=0.9)
            bt = C.Batches(len(d['Xtr']), BS, 7)
            for _ in range(10):
                b = next(bt)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(r(d['Xtr'][b]), d['ytr'][b]).backward()
                opt.step()
            for pa, pb in zip(r.parameters(), m.parameters()):
                worst = max(worst, float((pa - pb).detach().abs().max()))
        chk(worst < 2e-4, f'10 stacked steps == torch.optim.SGD per net {type(mods[0]).__name__} ({worst:.1e})')
    # parameter counts of the from-scratch pair
    b = CNN(seed=0)
    lp = LoopCNN(b, 2, 3, 2, 'lin')
    chk(C.n_params(lp) - C.n_params(b) == 256 and C.n_params(CNN(seed=0, n_extra=1)) - C.n_params(b) == 272,
        'lin path 256 parameters; plain-param control adds a 1 x 1 conv layer with 272')
    print('ALL PASS' if ok else 'SOME FAILED', flush=True)
    return ok


# ----------------------------------------------------------------------------- parts

def save_net(m, name):
    os.makedirs(NETS, exist_ok=True)
    torch.save(m.state_dict(), os.path.join(NETS, name))


def load_base(s, lr, st):
    m = CNN(seed=s)
    m.load_state_dict(torch.load(os.path.join(NETS, f'base_s{s}_lr{lr}_st{st}.pt'), weights_only=True))
    return m


def part_base(rec, digits):
    done = {(r['lr'], r['steps'], r['seed']) for r in rows('base-tune')}
    metas, mods, lrs, streams = [], [], [], []
    for lr in BASE_LRS:
        for s in TUNE:
            if all((lr, st, s) in done for st in BASE_STEPS):
                continue
            metas.append(dict(item='cnn', stage='base-tune', arm='base', cfg='cnn4', lr=lr, seed=s, opt='sgd'))
            mods.append(CNN(seed=s)); lrs.append(lr); streams.append((s, s))
    if mods:
        t0 = time.time()
        run(rec, metas, mods, lrs, streams, digits, max(BASE_STEPS), BASE_STEPS, False,
            save=lambda st, mt, m: save_net(m, f'base_s{mt["seed"]}_lr{mt["lr"]}_st{st}.pt'))
        log(f'base tuning done in {time.time() - t0:.0f}s')
    (lr, st), mv = pick(rows('base-tune'), lambda r: (r['lr'], r['steps']),
                        [(a, b) for a in BASE_LRS for b in BASE_STEPS], lambda k: k[1])
    log(f'base recipe: lr {lr} steps {st} (tuning val {mv:.4f})')
    done = {r['seed'] for r in rows('base-final')}
    seeds = [s for s in FINAL if s not in done]
    if seeds:
        metas = [dict(item='cnn', stage='base-final', arm='base', cfg='cnn4', lr=lr, seed=s, opt='sgd',
                      tuning_val=mv) for s in seeds]
        run(rec, metas, [CNN(seed=s) for s in seeds], [lr] * len(seeds), [(s, s) for s in seeds], digits,
            st, [st], True, save=lambda stp, mt, m: save_net(m, f'base_s{mt["seed"]}_lr{lr}_st{stp}.pt'))
    return lr, st


@torch.no_grad()
def part_zs(rec, digits, lr, st):
    done = {(r['variant'], r['i'], r['j'], r['T'], r['seed']) for r in rows('zs')}
    for s in FINAL:
        d = digits(s)
        base = load_base(s, lr, st)
        bva = S.score(base, d['Xva'], d['yva'], NOUT, 0.1)[0]
        bte = S.score(base, d['Xte'], d['yte'], NOUT, 0.1)[0]
        for (i, j) in PAIRS:
            for v, Ts, init in (('rep', ZS_T, 'zero'), ('add', ZS_T, 'zero'), ('lin', ZS_T_LIN, 'random')):
                for TT in Ts:
                    if (v, i, j, TT, s) in done:
                        continue
                    m = LoopCNN(base, i, j, TT, v, path_init=init, alpha0=1.0 if v == 'add' else None, seed=s)
                    assert float((m(d['Xva'][:64], T=1) - base(d['Xva'][:64])).abs().max()) < 1e-5
                    va = S.score(m, d['Xva'], d['yva'], NOUT, 0.1)
                    te = S.score(m, d['Xte'], d['yte'], NOUT, 0.1)
                    _, zs = m(d['Xte'], T=2, trace=True)
                    z1, z2 = zs[0].flatten(1), zs[1].flatten(1)
                    ratio = float(((z2 - z1).norm(dim=1) / z1.norm(dim=1).clamp_min(1e-12)).mean())
                    rec.write(item='cnn', stage='zs', arm='zs', variant=v, i=i, j=j, T=TT, path_init=init,
                              alpha0=1.0 if v == 'add' else None, seed=s, base_val=bva, base_test=bte,
                              val=va[0], test=te[0], finite=va[2] and te[2], fp_ratio=ratio,
                              params=C.n_params(m), macs=m.macs(), base_macs=macs_of(base),
                              base_lr=lr, base_steps=st)
    log('zero-shot done')


def ft_cfgs():
    return [(v, i, j, TT) for v in ('rep', 'add', 'lin') for (i, j) in PAIRS for TT in (2, 3)]


def sc_cfgs():
    return [(v, i, j, TT) for v in ('rep', 'add', 'lin') for (i, j) in PAIRS for TT in (2, 3, 4)]


def cname(c):
    return f'{c[0]}_{c[1]}{c[2]}_T{c[3]}'


def make_ft(cfg, base):
    if cfg is None:
        return copy.deepcopy(base)
    v, i, j, TT = cfg
    return LoopCNN(copy.deepcopy(base), i, j, TT, v, path_init='zero')     # add: alpha0 = 0


def make_sc(cfg, s):
    if cfg == 'plain-same':
        return CNN(seed=s)
    if cfg == 'plain-param-lin':
        return CNN(seed=s, n_extra=1)
    v, i, j, TT = cfg
    return LoopCNN(CNN(seed=s), i, j, TT, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)


def part_ft(rec, digits, blr, bst):
    bases = {s: load_base(s, blr, bst) for s in TUNE + FINAL}
    lr1, s1 = FT_S1
    done = {(r['cfg'], r['lr'], r['steps'], r['seed']) for r in rows('ft-s1')}
    for n, cfg in enumerate(ft_cfgs()):
        seeds = [s for s in TUNE if (cname(cfg), lr1, s1, s) not in done]
        if not seeds:
            continue
        metas = [dict(item='cnn', stage='ft-s1', arm='ft-loop', cfg=cname(cfg), variant=cfg[0], i=cfg[1],
                      j=cfg[2], T=cfg[3], lr=lr1, seed=s, opt='sgd') for s in seeds]
        t0 = time.time()
        run(rec, metas, [make_ft(cfg, bases[s]) for s in seeds], [lr1] * len(seeds),
            [(s, 1000 + s) for s in seeds], digits, s1, [s1], False)
        log(f'ft stage1 [{n + 1}/{len(ft_cfgs())}] {cname(cfg)} {time.time() - t0:.0f}s')
    costs = {cname(c): make_ft(c, bases[TUNE[0]]).macs() for c in ft_cfgs()}
    cn, mv = pick([r for r in rows('ft-s1') if r['steps'] == s1], lambda r: r['cfg'],
                  [cname(c) for c in ft_cfgs()], lambda k: costs[k])
    cfg = [c for c in ft_cfgs() if cname(c) == cn][0]
    log(f'ft stage-1 pick {cn} (val {mv:.4f})')
    arms = [('ft-loop', cfg), ('ft-noloop', None)]
    done = {(r['arm'], r['cfg'], r['lr'], r['steps'], r['seed']) for r in rows('ft-s2')}
    for arm, c in arms:
        name = cname(c) if c else 'cnn4'
        metas, mods, lrs, streams = [], [], [], []
        for lr in FT_LRS:
            for s in TUNE:
                if all((arm, name, lr, st, s) in done for st in FT_STEPS):
                    continue
                metas.append(dict(item='cnn', stage='ft-s2', arm=arm, cfg=name, matched_cfg=cn, lr=lr, seed=s,
                                  opt='sgd', **({} if c is None else dict(variant=c[0], i=c[1], j=c[2], T=c[3]))))
                mods.append(make_ft(c, bases[s])); lrs.append(lr); streams.append((s, 1000 + s))
        if mods:
            t0 = time.time()
            run(rec, metas, mods, lrs, streams, digits, max(FT_STEPS), FT_STEPS, False)
            log(f'ft stage2 {arm} {time.time() - t0:.0f}s')
    done = {(r['arm'], r['seed']) for r in rows('ft-final')}
    for arm, c in arms:
        name = cname(c) if c else 'cnn4'
        (lr, st), mv = pick([r for r in rows('ft-s2') if r['arm'] == arm and r['cfg'] == name],
                            lambda r: (r['lr'], r['steps']), [(a, b) for a in FT_LRS for b in FT_STEPS],
                            lambda k: k[1])
        log(f'ft final {arm} {name}: lr {lr} steps {st} (tuning val {mv:.4f})')
        seeds = [s for s in FINAL if (arm, s) not in done]
        if not seeds:
            continue
        metas = [dict(item='cnn', stage='ft-final', arm=arm, cfg=name, matched_cfg=cn, lr=lr, seed=s, opt='sgd',
                      tuning_val=mv, **({} if c is None else dict(variant=c[0], i=c[1], j=c[2], T=c[3])))
                 for s in seeds]
        run(rec, metas, [make_ft(c, bases[s]) for s in seeds], [lr] * len(seeds),
            [(s, 1000 + s) for s in seeds], digits, st, [st], True)


def part_sc(rec, digits, blr, bst):
    done = {(r['cfg'], r['lr'], r['steps'], r['seed']) for r in rows('sc-s1')}
    for n, cfg in enumerate(sc_cfgs()):
        seeds = [s for s in TUNE if (cname(cfg), blr, bst, s) not in done]
        if not seeds:
            continue
        metas = [dict(item='cnn', stage='sc-s1', arm='sc-loop', cfg=cname(cfg), variant=cfg[0], i=cfg[1],
                      j=cfg[2], T=cfg[3], lr=blr, seed=s, opt='sgd') for s in seeds]
        t0 = time.time()
        run(rec, metas, [make_sc(cfg, s) for s in seeds], [blr] * len(seeds), [(s, s) for s in seeds],
            digits, bst, [bst], False)
        log(f'sc stage1 [{n + 1}/{len(sc_cfgs())}] {cname(cfg)} {time.time() - t0:.0f}s')
    costs = {cname(c): make_sc(c, 0).macs() for c in sc_cfgs()}
    cn, mv = pick([r for r in rows('sc-s1') if r['steps'] == bst and r['lr'] == blr], lambda r: r['cfg'],
                  [cname(c) for c in sc_cfgs()], lambda k: costs[k])
    cfg = [c for c in sc_cfgs() if cname(c) == cn][0]
    log(f'sc stage-1 pick {cn} (val {mv:.4f})')
    ctrl = 'plain-param-lin' if cfg[0] == 'lin' else 'plain-same'
    arms = [('sc-loop', cfg, cn), ('sc-plain-param', ctrl, 'cnn4+1x1' if cfg[0] == 'lin' else 'cnn4')]
    done = {(r['arm'], r['cfg'], r['lr'], r['steps'], r['seed']) for r in rows('sc-s2')}
    for arm, c, name in arms:
        metas, mods, lrs, streams = [], [], [], []
        for lr in SC_LRS:
            for s in TUNE:
                if all((arm, name, lr, st, s) in done for st in SC_STEPS):
                    continue
                metas.append(dict(item='cnn', stage='sc-s2', arm=arm, cfg=name, matched_cfg=cn, lr=lr, seed=s,
                                  opt='sgd'))
                mods.append(make_sc(c, s)); lrs.append(lr); streams.append((s, s))
        if mods:
            t0 = time.time()
            run(rec, metas, mods, lrs, streams, digits, max(SC_STEPS), SC_STEPS, False)
            log(f'sc stage2 {arm} {time.time() - t0:.0f}s')
    done = {(r['arm'], r['seed']) for r in rows('sc-final')}
    for arm, c, name in arms:
        (lr, st), mv = pick([r for r in rows('sc-s2') if r['arm'] == arm and r['cfg'] == name],
                            lambda r: (r['lr'], r['steps']), [(a, b) for a in SC_LRS for b in SC_STEPS],
                            lambda k: k[1])
        log(f'sc final {arm} {name}: lr {lr} steps {st} (tuning val {mv:.4f})')
        seeds = [s for s in FINAL if (arm, s) not in done]
        if not seeds:
            continue
        metas = [dict(item='cnn', stage='sc-final', arm=arm, cfg=name, matched_cfg=cn, lr=lr, seed=s, opt='sgd',
                      tuning_val=mv) for s in seeds]
        run(rec, metas, [make_sc(c, s) for s in seeds], [lr] * len(seeds), [(s, s) for s in seeds], digits,
            st, [st], True)


def main(argc: int, *argv: str) -> int:
    global REC, NETS, BASE_STEPS, FT_STEPS, SC_STEPS, FT_S1, FINAL, ZS_T
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'base', 'zs', 'ft', 'sc', 'all'])
    ap.add_argument('--rec', default='t3_cnn')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    REC = a.rec
    if a.smoke:
        NETS = os.path.join(T.RESULTS, 't3_smoke_cnn_nets')
        BASE_STEPS, FT_STEPS, SC_STEPS, FT_S1, FINAL, ZS_T = [10, 20], [5, 10], [10, 20], (0.01, 10), [0, 1], (2, 8)
        globals()['ft_cfgs'] = lambda: [('rep', 2, 3, 2), ('lin', 2, 4, 2)]
        globals()['sc_cfgs'] = lambda: [('add', 3, 4, 2), ('lin', 2, 3, 3)]
    if a.mode == 'check':
        return 0 if check() else 1
    if not check():
        return 1
    rec = T.Recorder(REC, CODE)
    digits = Digits()
    blr, bst = part_base(rec, digits)
    if a.mode in ('zs', 'all'):
        part_zs(rec, digits, blr, bst)
    if a.mode in ('ft', 'all'):
        part_ft(rec, digits, blr, bst)
    if a.mode in ('sc', 'all'):
        part_sc(rec, digits, blr, bst)
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
