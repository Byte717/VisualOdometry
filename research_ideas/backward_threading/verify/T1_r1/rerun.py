"""Review T1_r1: from-scratch rerun of a stratified sample of T1 runs with my own implementation.

Independent of t1_lib / t1_run / t1_zs / t1_base: base nets are retrained from init with common.sgd_steps
(init seed s, stream common.Batches(n, 64, s), SGD momentum 0.9, the recorded base recipe); arms are built
from SPEC.md T1 with the frozen tcommon classes (Looped, Adapted, deepen) and fine-tuned with
common.sgd_steps on stream Batches(n, 64, 1000 + s) (the stream the builder documents). Zero-shot rows
recompute val / test accuracy and the fixed-point ratio by hand from tcommon.phi.

Each output row carries my values and the builder's recorded values and equality flags (bit for bit).
Writes verify/T1_r1/rerun_w<w>.jsonl (append-only, one row per run).
Usage: rerun.py <worker> <n_workers>
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(os.path.dirname(HERE))
PG = os.path.join(os.path.dirname(BT), 'partition_gradient')
sys.path.insert(0, os.path.join(PG, 'code'))
sys.path.insert(0, os.path.join(BT, 'code'))
import common as C  # noqa: E402
import tcommon as TC  # noqa: E402

P_PATH = {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}


def jl(name):
    with open(os.path.join(BT, 'results', f'{name}.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


class Out:
    def __init__(self, path):
        self.f = open(path, 'a', buffering=1)

    def write(self, **row):
        row['t'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


def chance(n_out):
    return 0.5 if n_out == 1 else 1.0 / n_out


@torch.no_grad()
def acc(m, X, y, n_out):
    out = m(X)
    if not bool(torch.isfinite(out).all()):
        return chance(n_out), out
    return C.evaluate(m, X, y, n_out)[0], out


_D = {}


def data(task, s):
    if (task, s) not in _D:
        _D[(task, s)] = C.TASKS[task](s)
    return _D[(task, s)]


def fresh_base(arch, D, s):
    if arch == 'res64':
        return TC.ResMLP(D['d_in'], 64, 5, D['n_out'], seed=s)
    w = 32 if arch == 'mlp32' else 64
    return C.MLP(D['d_in'], [w] * 5, D['n_out'], seed=s)


_BASE = {}


def train_base(arch, task, s, lr, steps):
    """Base net from scratch; cached in memory as a state dict."""
    k = (arch, task, s, lr, steps)
    if k not in _BASE:
        D = data(task, s)
        m = fresh_base(arch, D, s)
        C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, s), steps, lr)
        _BASE[k] = {n: p.detach().clone() for n, p in m.state_dict().items()}
    D = data(task, s)
    m = fresh_base(arch, D, s)
    m.load_state_dict(_BASE[k])
    return m


def parse(cfgkey):
    d = dict(kv.split('=') for kv in cfgkey.split('|'))
    return {k: (None if v == 'None' else (v if k in ('variant', 'kind') else int(v))) for k, v in d.items()}


def build(arm, base, c, s):
    """SPEC T1 arms. Returns (model, trainable params)."""
    if arm in ('ft-loop', 'lo-loop'):
        m = TC.Looped(base, c['i'], c['j'], c['T'], c['variant'], path_init='zero',
                      alpha0=0.0 if c['variant'] == 'add' else None, seed=s)
    elif arm == 'ft-loop-random':
        m = TC.Looped(base, c['i'], c['j'], c['T'], c['variant'], path_init='random', seed=s)
        for p in m.path_parameters():
            p.requires_grad_(False)
    elif arm == 'ft-noloop':
        m = base
    elif arm in ('ft-adapter', 'lo-adapter'):
        m = TC.Adapted(base, c['j'], c['kind'], path_init='zero', seed=s)
    elif arm == 'ft-deeper':
        m = TC.deepen(base, c['j'], c['n_new'])
    else:
        raise ValueError(arm)
    if arm.startswith('lo-'):
        for p in base.parameters():
            p.requires_grad_(False)
        tr = list(m.path_parameters())
    else:
        tr = [p for p in m.parameters() if p.requires_grad]
    return m, tr


def run_ft(out, row):
    """Fine-tune one builder row from scratch (base retrained) and compare."""
    t0 = time.time()
    arch, task, s, arm = row['arch'], row['task'], row['seed'], row['arm']
    D = data(task, s)
    base = train_base(arch, task, s, row['base_lr'], row['base_steps'])
    bval = acc(base, D['Xva'], D['yva'], D['n_out'])[0]
    with torch.no_grad():
        y0 = base(D['Xva']).clone()
    c = parse(row['cfg'])
    m, tr = build(arm, base, c, s)
    v0, o0 = acc(m, D['Xva'], D['yva'], D['n_out'])
    maxdiff0 = float((o0 - y0).abs().max()) if o0.shape == y0.shape else None
    frozen_before = None
    if arm == 'ft-loop-random':
        frozen_before = [p.detach().clone() for p in m.path_parameters()]
    opt = torch.optim.SGD(tr, lr=row['lr'], momentum=0.9)
    C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], C.Batches(len(D['Xtr']), 64, 1000 + s), row['steps'], row['lr'],
                opt=opt)
    va = acc(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = acc(m, D['Xte'], D['yte'], D['n_out'])[0] if row.get('test') is not None else None
    frozen_ok = None
    if frozen_before is not None:
        frozen_ok = all(torch.equal(a, b) for a, b in zip(frozen_before, m.path_parameters()))
    base_frozen_ok = None
    if arm.startswith('lo-'):
        ref = train_base(arch, task, s, row['base_lr'], row['base_steps'])
        base_frozen_ok = all(torch.equal(a, b) for a, b in zip(ref.parameters(), base.parameters()))
    macs = m.macs() if hasattr(m, 'macs') else TC.plain_macs(m)
    rec = dict(kind='ft', stage=row['stage'], arch=arch, task=task, seed=s, arm=arm, cfg=row['cfg'], lr=row['lr'],
               steps=row['steps'], base_val=bval, val0=v0, val=va, test=te, step0_max_logit_diff=maxdiff0,
               random_path_frozen=frozen_ok, lo_base_frozen=base_frozen_ok,
               params=int(sum(p.numel() for p in m.parameters())), trainable=int(sum(p.numel() for p in tr)), macs=int(macs),
               b_base_val=row['base_val'], b_val0=row['val0'], b_val=row['val'], b_test=row.get('test'),
               b_params=row['params'], b_trainable=row['trainable'], b_macs=row['macs'], b_diverged=row.get('diverged'),
               eq_val=va == row['val'], eq_test=(te == row.get('test')), eq_val0=v0 == row['val0'],
               eq_base_val=bval == row['base_val'], train_s=round(time.time() - t0, 2))
    out.write(**rec)
    return rec


def run_base(out, arch, task, s, lr, steps, brow):
    D = data(task, s)
    m = train_base(arch, task, s, lr, steps)
    va = acc(m, D['Xva'], D['yva'], D['n_out'])[0]
    te = acc(m, D['Xte'], D['yte'], D['n_out'])[0]
    f = os.path.join(BT, 'results', 't1_nets', f'{arch}_{task}_s{s}_lr{lr}_st{steps}.pt')
    sd = torch.load(f, weights_only=True)
    same = all(torch.equal(sd[k], v) for k, v in m.state_dict().items()) and set(sd) == set(m.state_dict())
    out.write(kind='base', arch=arch, task=task, seed=s, lr=lr, steps=steps, val=va, test=te,
              b_val=brow.get('val') if brow else None, b_test=brow.get('test') if brow else None,
              eq_val=(va == brow['val']) if brow else None,
              eq_test=(te == brow['test']) if brow and 'test' in brow else None, weights_bit_equal=same)


def run_zs(out, arch, task, s, lr, steps, zrows):
    """All zero-shot configurations of one (arch, task, seed), recomputed by hand."""
    D = data(task, s)
    base = train_base(arch, task, s, lr, steps)
    bte = acc(base, D['Xte'], D['yte'], D['n_out'])[0]
    hs = TC.plain_forward_hidden(base, D['Xte'])
    n_eq = n_tot = 0
    worst_ratio = 0.0
    for r in zrows:
        v, i, j, T = r['variant'], r['i'], r['j'], r['T']
        if v in ('rep', 'add'):
            m = TC.Looped(base, i, j, T, v, alpha0=1.0 if v == 'add' else None, seed=s)
        else:
            m = TC.Looped(base, i, j, T, v, path_init='random', seed=s)
        va = acc(m, D['Xva'], D['yva'], D['n_out'])[0]
        te = acc(m, D['Xte'], D['yte'], D['n_out'])[0]
        with torch.no_grad():
            u = D['Xte'] if i == 1 else hs[i - 2]
            z1 = hs[j - 1]
            if v == 'rep':
                c = z1
            elif v == 'add':
                c = u + 1.0 * z1
            elif v == 'lin':
                c = u + m.Fp(z1)
            else:
                c = u + m.G2(F.relu(m.G1(z1)))
            z2 = c
            for k in range(i, j + 1):
                z2 = TC.phi(base, k, z2)
            n1 = z1.norm(dim=1)
            ok = n1 > 0
            ratio = float(((z2 - z1).norm(dim=1)[ok] / n1[ok]).mean())
        rel = abs(ratio - r['ratio']) / max(abs(r['ratio']), 1e-12)
        worst_ratio = max(worst_ratio, rel)
        eq = va == r['val'] and te == r['test']
        n_eq += eq
        n_tot += 1
        out.write(kind='zs', arch=arch, task=task, seed=s, variant=v, i=i, j=j, T=T, val=va, test=te, ratio=ratio,
                  n_zero=int((~ok).sum()), b_val=r['val'], b_test=r['test'], b_ratio=r['ratio'],
                  b_n_zero=r.get('ratio_n_zero'), eq_acc=eq, ratio_rel_diff=rel, base_test=bte,
                  b_base_test=r['base_test'], drop=100 * (bte - te))
    print(f'zs {arch} {task} s{s}: {n_eq}/{n_tot} acc equal; worst ratio rel diff {worst_ratio:.2e}', flush=True)


def sample():
    """The stratified sample: list of (kind, payload)."""
    s1, s2, fin, full = jl('t1_s1'), jl('t1_s2'), jl('t1_final'), jl('t1_full')
    zs = jl('t1_zs')
    base = jl('t1_base')
    items = []
    # 1. final rows: every mlp64 arm on every task, 2 seeds each (different seeds per task)
    fseeds = {'planted': (0, 5), 'global': (1, 6), 'digits2': (2, 7), 'digits10': (3, 8)}
    for r in fin:
        if r['arch'] == 'mlp64' and r['seed'] in fseeds[r['task']]:
            items.append(('ft', r))
    # mlp32 / res64: ft-loop and ft-noloop, 1 seed per task (mlp32 digits10 seed 2 = the diverged run)
    oseeds = {('mlp32', 'planted'): 4, ('mlp32', 'global'): 9, ('mlp32', 'digits2'): 0, ('mlp32', 'digits10'): 2,
              ('res64', 'planted'): 1, ('res64', 'global'): 3, ('res64', 'digits2'): 5, ('res64', 'digits10'): 7}
    for r in fin:
        if r['arch'] != 'mlp64' and r['seed'] == oseeds[(r['arch'], r['task'])]:
            items.append(('ft', r))
    # 2. tuning-stage rows
    want_s1 = [('mlp64', 'planted', 100, 'ft-loop', 'variant=rep|i=2|j=3|T=2'),
               ('mlp64', 'global', 101, 'ft-loop', 'variant=lin|i=1|j=3|T=3'),     # diverged
               ('mlp64', 'digits2', 102, 'ft-loop', 'variant=mlp|i=4|j=5|T=2'),
               ('mlp64', 'digits10', 100, 'lo-loop', 'variant=add|i=4|j=5|T=2'),
               ('mlp64', 'planted', 101, 'lo-adapter', 'variant=None|i=None|j=5|T=None|kind=lin'),
               ('mlp64', 'global', 100, 'lo-loop', 'variant=lin|i=3|j=5|T=3'),
               ('res64', 'global', 100, 'ft-loop', 'variant=rep|i=4|j=5|T=2'),
               ('mlp32', 'digits10', 101, 'ft-loop', 'variant=lin|i=1|j=5|T=3'),
               ('mlp32', 'digits10', 101, 'ft-loop', 'variant=mlp|i=1|j=5|T=3')]
    for a, t, s, arm, ck in want_s1:
        rr = [r for r in s1 if r['arch'] == a and r['task'] == t and r['seed'] == s and r['arm'] == arm
              and r['cfg'].startswith(ck)]
        assert len(rr) == 1, (a, t, s, arm, ck, len(rr))
        items.append(('ft', rr[0]))
    want_s2 = [('mlp64', 'global', 100, 'ft-deeper', 0.03, 2000), ('mlp64', 'digits2', 101, 'ft-loop-random', 0.01, 2000),
               ('mlp64', 'digits10', 102, 'ft-adapter', 0.003, 1000), ('mlp64', 'planted', 100, 'lo-loop', 0.03, 1000),
               ('mlp64', 'global', 102, 'ft-noloop', 0.01, 1000)]
    for a, t, s, arm, lr, stp in want_s2:
        rr = [r for r in s2 if r['arch'] == a and r['task'] == t and r['seed'] == s and r['arm'] == arm
              and r['lr'] == lr and r['steps'] == stp]
        assert len(rr) == 1
        items.append(('ft', rr[0]))
    want_full = [('planted', 6, 'variant=lin|i=1|j=5|T=3'), ('digits10', 4, 'variant=lin|i=1|j=5|T=3'),
                 ('global', 2, 'variant=lin|i=1|j=3|T=3'), ('digits10', 3, 'variant=rep|i=2|j=5|T=3'),
                 ('planted', 6, 'variant=None')]
    for t, s, ck in want_full:
        rr = [r for r in full if r['task'] == t and r['seed'] == s and r['cfg'].startswith(ck)]
        assert len(rr) == 1
        items.append(('ft', rr[0]))
    # 3. base nets used above, bit-compared with the cached weights
    brow = {}
    for r in base:
        if r.get('kind') in ('final', 'tune', 'tune-e6a'):
            brow[(r['arch'], r['task'], r['seed'], r['lr'], r['steps'])] = r
    keys = sorted({(r['arch'], r['task'], r['seed'], r['base_lr'], r['base_steps']) for _, r in items})
    # 4. zero-shot: all 88 configurations for 4 (arch, task, seed)
    zsel = [('mlp64', 'planted', 0), ('mlp64', 'digits10', 3), ('res64', 'global', 1), ('mlp32', 'digits2', 4)]
    zitems = []
    for a, t, s in zsel:
        rr = [r for r in zs if r['arch'] == a and r['task'] == t and r['seed'] == s and r['variant'] != 'none']
        zitems.append(('zs', (a, t, s, rr[0]['base_lr'], rr[0]['base_steps'], rr)))
        keys.append((a, t, s, rr[0]['base_lr'], rr[0]['base_steps']))
    keys = sorted(set(keys))
    return [('base', (k, brow.get(k))) for k in keys] + items + zitems


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    w, n = int(argv[1]), int(argv[2])
    out = Out(os.path.join(HERE, f'rerun_w{w}.jsonl'))
    its = sample()
    # group by base net so each worker retrains a base once
    its_w = [x for k, x in enumerate(its) if k % n == w]
    print(f'worker {w}: {len(its_w)} of {len(its)} items', flush=True)
    for kind, p in its_w:
        try:
            if kind == 'base':
                (a, t, s, lr, st), br = p
                run_base(out, a, t, s, lr, st, br)
            elif kind == 'ft':
                r = run_ft(out, p)
                print(f"{p['stage']} {p['arch']} {p['task']} s{p['seed']} {p['arm']} {p['cfg'][:28]} lr{p['lr']} "
                      f"st{p['steps']}: val eq {r['eq_val']} test eq {r['eq_test']} ({r['train_s']}s)", flush=True)
            else:
                run_zs(out, *p)
        except Exception as e:  # recorded, never dropped
            out.write(kind='error', item=str(p)[:300], error=f'{type(e).__name__}: {e}')
            print('ERROR', kind, e, flush=True)
    print(f'EXIT rerun worker {w} 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
