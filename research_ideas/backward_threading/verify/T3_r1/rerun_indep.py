"""Reviewer reproduction (T3 round 1), part B: an independent, faithful reimplementation of single T3 runs.

No t3_* code is used. Every net is built with the frozen constructors (common.MLP, tcommon.Looped) or, for the
CNN, with this file's own nn.Conv2d model (same init rule as the builder's description: He-uniform bound
sqrt(6 / fan_in) from torch.Generator().manual_seed(seed) in layer order, zero biases). Each net is trained ALONE
with torch.optim (SGD momentum 0.9 or Adam defaults), the frozen loss (common.loss_fn) and the SPEC's data
streams, and scored with common.evaluate. A stacked run and a single run round differently, and training is
chaotic over thousands of steps, so the comparison with the builder is statistical (per-seed accuracy
differences), not bit for bit.

Usage (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python rerun_indep.py <set>
Sets: pointer (width 64, K 2/3/4, all four arms, seeds 0 and 1, the builder's picked recipes),
      pointer_rest (the same for K 3 and 4, seeds 2-9),
      extrap (ex-loop with explicit K groups, ex-loop-fixT, ex-plain-param; seeds 0 and 1),
      cnn (base, zero-shot cells, ft-loop / ft-noloop, sc-loop; seeds 0 and 1).
Rows: verify/T3_r1/rerun_indep_<set>.jsonl.
"""
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import vrec
from vrec import T, C

CODE = [os.path.abspath(__file__), os.path.join(vrec.HERE, 'vrec.py'), os.path.join(vrec.CODE_DIR, 'tcommon.py'),
        os.path.join(T.PG_CODE, 'common.py')]


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def make_opt(params, o, lr):
    return torch.optim.Adam(params, lr=lr) if o == 'adam' else torch.optim.SGD(params, lr=lr, momentum=0.9)


@torch.no_grad()
def acc(model, X, y, n_out):
    out = model(X)
    if not bool(torch.isfinite(out).all()):
        return None
    return C.evaluate(model, X, y, n_out)[0]


# ----------------------------------------------------------------------------- pointer

def pointer_net(arm, s, d_in=42, w=64):
    if arm == 'sc-loop':           # mlp_12_T2, zero path (G2 = 0)
        return T.Looped(C.MLP(d_in, [w] * 5, 6, seed=s), 1, 2, 2, 'mlp', path_init='zero', seed=s)
    depth = {'sc-plain-same': 5, 'sc-plain-param': 7, 'sc-plain-flop': 9, 'sc-plain-flop-d8': 8}[arm]
    return C.MLP(d_in, [w] * depth, 6, seed=s)


def run_pointer(rec, Ks=(3, 4, 2), seeds=(0, 1)):
    orig = [r for r in vrec.builder('t3_pointer') if r['stage'] == 'final' and r['width'] == 64]
    for K in Ks:
        for arm in ('sc-loop', 'sc-plain-param', 'sc-plain-same', 'sc-plain-flop'):
            for s in seeds:
                o = [r for r in orig if r['K'] == K and r['arm'] == arm and r['seed'] == s][0]
                P = T.pointer_task(n=6, K=K, seed=s)
                torch.manual_seed(0)
                m = pointer_net(arm, s)
                assert C.n_params(m) == o['params']
                opt = make_opt(m.parameters(), o['opt'], o['lr'])
                gen = torch.Generator().manual_seed(70_000 + s)
                t0 = time.time()
                bad = False
                m.train()
                for step in range(o['steps']):
                    X, y = P['sampler'](128, gen)
                    opt.zero_grad(set_to_none=True)
                    loss = C.loss_fn(m(X), y, 6)
                    if not bool(torch.isfinite(loss)):
                        bad = True
                    loss.backward()
                    opt.step()
                va = acc(m, P['Xva'], P['yva'], 6)
                te = acc(m, P['Xte'], P['yte'], 6)
                rec.write(item='pointer', set='indep', arm=arm, K=K, seed=s, cfg=o['cfg'], opt=o['opt'], lr=o['lr'],
                          steps=o['steps'], val=va, test=te, diverged=bad, params=C.n_params(m),
                          orig_val=o['val'], orig_test=o['test'], d_test_pts=None if te is None else 100 * (te - o['test']),
                          elapsed_s=round(time.time() - t0, 1))
                log(f'pointer K{K} {arm} s{s}: test {te:.4f} (builder {o["test"]:.4f}) val {va:.4f} '
                    f'(builder {o["val"]:.4f}) {time.time() - t0:.0f}s')


# ----------------------------------------------------------------------------- extrapolation

def run_extrap(rec):
    orig = [r for r in vrec.builder('t3_extrap') if r['stage'] == 'final']
    for arm in ('ex-loop', 'ex-loop-fixT', 'ex-plain-param'):
        for s in (0, 1):
            o = [r for r in orig if r['arm'] == arm and r['seed'] == s][0]
            P = T.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8)
            val = {K: P['make'](2000, torch.Generator().manual_seed(90_000 + 100 * s + K), K) for K in (1, 2, 3)}
            test = {K: P['make'](5000, torch.Generator().manual_seed(80_000 + 100 * s + K), K) for K in range(1, 7)}
            if arm == 'ex-plain-param':
                m = C.MLP(50, [64] * 7, 6, seed=s)
            else:
                m = T.Looped(C.MLP(50, [64] * 5, 6, seed=s), 1, 2, 3, 'mlp', path_init='zero', seed=s)
            assert C.n_params(m) == o['params']
            opt = make_opt(m.parameters(), o['opt'], o['lr'])
            gen = torch.Generator().manual_seed(70_000 + s)
            t0 = time.time()
            m.train()
            for step in range(o['steps']):
                Ks = torch.randint(1, 4, (128,), generator=gen)
                X, y = P['make'](128, gen, Ks)
                opt.zero_grad(set_to_none=True)
                if arm == 'ex-loop':          # explicit groups: each K group runs T = K passes (c = 0)
                    loss = 0.0
                    for K in (1, 2, 3):
                        g = Ks == K
                        if g.any():
                            loss = loss + F.cross_entropy(m(X[g], T=K), y[g], reduction='sum')
                    loss = loss / 128
                else:
                    loss = C.loss_fn(m(X), y, 6)
                loss.backward()
                opt.step()
            m.eval()
            row = dict(item='extrap', set='indep', arm=arm, seed=s, opt=o['opt'], lr=o['lr'], steps=o['steps'],
                       params=C.n_params(m), elapsed_s=round(time.time() - t0, 1))
            with torch.no_grad():
                for K in range(1, 7):
                    X, y = test[K]
                    if arm == 'ex-plain-param':
                        pred = m(X).argmax(-1)
                    else:
                        pred = m(X, T=K if arm == 'ex-loop' else 3).argmax(-1)
                    row[f'test_K{K}'] = float((pred == y).float().mean())
                    row[f'orig_test_K{K}'] = o[f'test_K{K}']
                for K in (1, 2, 3):
                    X, y = val[K]
                    pred = (m(X) if arm == 'ex-plain-param' else m(X, T=K if arm == 'ex-loop' else 3)).argmax(-1)
                    row[f'val_K{K}'] = float((pred == y).float().mean())
                if arm == 'ex-loop':
                    # diagnostic: the K one-hot bits for K >= 4 hit untrained input weights; zero them
                    for K in (4, 5, 6):
                        X, y = test[K]
                        X0 = X.clone(); X0[:, 42:] = 0
                        row[f'test_K{K}_Kbits_zeroed'] = float((m(X0, T=K).argmax(-1) == y).float().mean())
                    # mechanism probe (RESULT 4.4 hypothesis a): with T passes, does the net output pi^T(s)
                    # whatever K is? Share of test inputs (K = 2 and K = 5 sets) where pred == pi^T(s).
                    for K in (2, 5):
                        X, y = test[K]
                        pi = X[:, :36].view(-1, 6, 6).argmax(2)
                        cur = X[:, 36:42].argmax(1)
                        for TT in range(1, 7):
                            cur = pi[torch.arange(len(cur)), cur]
                            pred = m(X, T=TT).argmax(-1)
                            row[f'agree_piT_T{TT}_onK{K}'] = float((pred == cur).float().mean())
                if arm in ('ex-plain-param',):
                    # what do plain nets output on unseen K? share equal to pi^k(s) for k = 1..3
                    for K in (4, 5, 6):
                        X, y = test[K]
                        pi = X[:, :36].view(-1, 6, 6).argmax(2)
                        cur = X[:, 36:42].argmax(1)
                        pred = m(X).argmax(-1)
                        for k in range(1, 4):
                            cur = pi[torch.arange(len(cur)), cur]
                            row[f'plain_pred_eq_pi{k}_onK{K}'] = float((pred == cur).float().mean())
            rec.write(**row)
            log(f'extrap {arm} s{s}: ' + ' '.join(f'K{K} {100 * row[f"test_K{K}"]:.2f} ({100 * o[f"test_K{K}"]:.2f})'
                                                  for K in range(1, 7)) + f' {time.time() - t0:.0f}s')


# ----------------------------------------------------------------------------- CNN

class MyCNN(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.convs = nn.ModuleList([nn.Conv2d(1, 16, 3, padding=1)] + [nn.Conv2d(16, 16, 3, padding=1) for _ in range(3)])
        self.fc = nn.Linear(16, 10)
        with torch.no_grad():
            for m in list(self.convs) + [self.fc]:
                b = math.sqrt(6.0 / m.weight[0].numel())
                m.weight.uniform_(-b, b, generator=g)
                m.bias.zero_()

    def layer(self, k, h):                      # conv layer k, 1-based
        return F.relu(self.convs[k - 1](h))

    def forward(self, x):
        h = x.view(-1, 1, 8, 8)
        for k in range(1, 5):
            h = self.layer(k, h)
        return self.fc(h.mean((2, 3)))


class MyLoop(nn.Module):
    def __init__(self, base, i, j, TT, v, alpha0=0.0, Fp_random=False, seed=0):
        super().__init__()
        self.base, self.i, self.j, self.TT, self.v = base, i, j, TT, v
        if v == 'add':
            self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        if v == 'lin':
            self.Fp = nn.Conv2d(16, 16, 1, bias=False)
            with torch.no_grad():
                if Fp_random:
                    g = torch.Generator().manual_seed(1_000_003 + seed)
                    b = math.sqrt(6.0 / 16)
                    self.Fp.weight.uniform_(-b, b, generator=g)
                else:
                    self.Fp.weight.zero_()

    def forward(self, x, T=None, trace=False):
        TT = self.TT if T is None else T
        h = x.view(-1, 1, 8, 8)
        for k in range(1, self.i):
            h = self.base.layer(k, h)
        u = z = h
        zs = []
        for t in range(TT):
            if t > 0:
                z = z if self.v == 'rep' else (u + self.alpha * z if self.v == 'add' else u + self.Fp(z))
            for k in range(self.i, self.j + 1):
                z = self.base.layer(k, z)
            zs.append(z)
        h = z
        for k in range(self.j + 1, 5):
            h = self.base.layer(k, h)
        out = self.base.fc(h.mean((2, 3)))
        return (out, zs) if trace else out


def train_cnn(m, d, lr, steps, bseed):
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    bt = C.Batches(len(d['Xtr']), 64, bseed)
    m.train()
    for _ in range(steps):
        b = next(bt)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(d['Xtr'][b]), d['ytr'][b]).backward()
        opt.step()
    return m


def run_cnn(rec):
    import copy
    orig = vrec.builder('t3_cnn')
    for s in (0, 1):
        d = C.task_digits10(s)
        t0 = time.time()
        base = train_cnn(MyCNN(s), d, 0.1, 2000, s)
        ob = [r for r in orig if r['stage'] == 'base-final' and r['seed'] == s][0]
        bte = acc(base, d['Xte'], d['yte'], 10)
        rec.write(item='cnn', set='indep', stage='base', seed=s, test=bte, val=acc(base, d['Xva'], d['yva'], 10),
                  orig_test=ob['test'], orig_val=ob['val'], params=C.n_params(base))
        log(f'cnn base s{s}: test {bte:.4f} (builder {ob["test"]:.4f}) {time.time() - t0:.0f}s')
        # zero-shot: every cell on this seed
        with torch.no_grad():
            for r in [r for r in orig if r['stage'] == 'zs' and r['seed'] == s]:
                m = MyLoop(base, r['i'], r['j'], r['T'], r['variant'], alpha0=1.0, Fp_random=(r['variant'] == 'lin'), seed=s)
                te = acc(m, d['Xte'], d['yte'], 10)
                _, zz = m(d['Xte'], T=2, trace=True)
                z1, z2 = zz[0].flatten(1), zz[1].flatten(1)
                ratio = float(((z2 - z1).norm(dim=1) / z1.norm(dim=1).clamp_min(1e-12)).mean())
                rec.write(item='cnn', set='indep', stage='zs', seed=s, variant=r['variant'], i=r['i'], j=r['j'], T=r['T'],
                          test=te, drop_pts=100 * (bte - te), orig_drop_pts=100 * (r['base_test'] - r['test']),
                          fp_ratio=ratio, orig_fp_ratio=r['fp_ratio'])
        log(f'cnn zero-shot s{s} done')
        # function preservation: zero-init add / lin loops equal the base at T = 3
        with torch.no_grad():
            mx = 0.0
            for (i, j) in ((2, 3), (2, 4), (3, 4)):
                for v in ('add', 'lin'):
                    m = MyLoop(base, i, j, 3, v, alpha0=0.0)
                    mx = max(mx, float((m(d['Xva']) - base(d['Xva'])).abs().max()))
        rec.write(item='cnn', set='indep', stage='fp-check', seed=s, max_abs_diff=mx)
        # fine-tuning: ft-loop add_23_T2 (alpha0 = 0) and ft-noloop, lr 0.003 / 1000, stream Batches(n, 64, 1000 + s)
        for arm in ('ft-loop', 'ft-noloop'):
            of = [r for r in orig if r['stage'] == 'ft-final' and r['arm'] == arm and r['seed'] == s][0]
            b2 = copy.deepcopy(base)
            m = MyLoop(b2, 2, 3, 2, 'add', alpha0=0.0) if arm == 'ft-loop' else b2
            train_cnn(m, d, of['lr'], of['steps'], 1000 + s)
            te = acc(m, d['Xte'], d['yte'], 10)
            rec.write(item='cnn', set='indep', stage='ft-final', arm=arm, seed=s, test=te, base_test=bte,
                      orig_test=of['test'], orig_base_test=ob['test'], alpha=float(m.alpha) if arm == 'ft-loop' else None)
            log(f'cnn {arm} s{s}: test {te:.4f} (builder {of["test"]:.4f}); own base {bte:.4f}')
        # from scratch: rep_23_T2 at lr 0.03 / 2000, streams (s, s)
        osc = [r for r in orig if r['stage'] == 'sc-final' and r['arm'] == 'sc-loop' and r['seed'] == s][0]
        m = MyLoop(MyCNN(s), 2, 3, 2, 'rep')
        train_cnn(m, d, osc['lr'], osc['steps'], s)
        te = acc(m, d['Xte'], d['yte'], 10)
        rec.write(item='cnn', set='indep', stage='sc-final', arm='sc-loop', seed=s, test=te, orig_test=osc['test'])
        log(f'cnn sc-loop s{s}: test {te} (builder {osc["test"]:.4f})')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    which = argv[1]
    rec = vrec.VRec(f'rerun_indep_{which}', CODE)
    if which == 'pointer_rest':      # seeds 2-9 at K = 3 and 4: with 'pointer' a full independent HT8
        run_pointer(rec, Ks=(3, 4), seeds=tuple(range(2, 10)))
    else:
        {'pointer': run_pointer, 'extrap': run_extrap, 'cnn': run_cnn}[which](rec)
    log('finished')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
