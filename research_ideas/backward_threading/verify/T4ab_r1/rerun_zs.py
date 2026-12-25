"""Review T4ab round 1: independent reimplementation of T4a (zero-shot damped / averaged / matched-noise loops).

Does not import t4ab_zs.py or tcommon.Looped. Hidden layers are applied from the base's nn.Linear weights with
F.linear; the loop, damping, averaging and the matched-noise move follow SPEC_T4 T4a literally:
  z_1 = B(u); plain loop z_{t+1} = B(c(u, z_t)) (rep: c = z; add: c = u + 1 * z)
  damped (eta < 1): z_{t+1} = (1 - eta) z_t + eta B(c(u, z_t)); eta = 1 is the plain loop
  avg: zbar = (z_1 + ... + z_T) / T  (summed in order t = 1..T, then divided by T)
  noise: z_noise = z_1 + |z_T - z_1| xi / |xi| per example, xi ~ N(0, I) from
         torch.Generator().manual_seed(110000 + seed); val drawn first, then test (as the builder's deviation 5).
Bases: the cached T1 bases (results/t1_nets/, read only) at the T1 pick recipe, or, with --nets DIR --seeds a-b,
bases trained by this review (fresh_bases.py) for fresh seeds.

Usage (from this folder):
  rerun_zs.py <out_name> [--seeds a-b] [--nets DIR] [--test-on-tune]
Writes <out_name>.jsonl here: one row per (arch, task, seed, variant, i, j, T, method, eta) and one base row per item.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CODE = os.path.join(ROOT, 'code')
sys.path.insert(0, CODE)
import tcommon as TC          # noqa: E402  (frozen; used for ResMLP / C.MLP constructors and the task data only)
from tcommon import C         # noqa: E402

ARCHS = ['mlp64', 'res64']
TASKS = ['planted', 'global', 'digits2', 'digits10']
VARS = ['rep', 'add']
TS = [2, 3, 4, 8]
ETAS = [1.0, 0.5, 0.25, 0.1]
PAIRS = [(i, j) for i in range(2, 6) for j in range(i + 1, 6)]
TUNE = [100, 101, 102]
FINAL = list(range(10))


def recipes():
    out = {}
    with open(os.path.join(ROOT, 'results', 't1_base.jsonl')) as f:
        for l in f:
            r = json.loads(l)
            if r.get('kind') == 'pick':
                out[(r['arch'], r['task'])] = (r['lr'], r['steps'])
    return out


def make(arch, D, seed):
    if arch == 'mlp64':
        return C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=seed)
    return TC.ResMLP(D['d_in'], 64, 5, D['n_out'], seed=seed)


def hid(net, k, h, res):
    lin = net.layers[k - 1]
    a = F.relu(F.linear(h, lin.weight, lin.bias))
    return h + a if (res and k >= 2) else a


def run_layers(net, a, b, h, res):
    for k in range(a, b + 1):
        h = hid(net, k, h, res)
    return h


def head(net, j, z, res):
    h = run_layers(net, j + 1, 5, z, res)
    lin = net.layers[-1]
    out = F.linear(h, lin.weight, lin.bias)
    return out.squeeze(-1) if out.shape[-1] == 1 else out


def accuracy(out, y, n_out):
    if not bool(torch.isfinite(out).all()):
        return (0.5 if n_out == 1 else 1.0 / n_out), False
    pred = (out > 0).long() if n_out == 1 else out.argmax(-1)
    return float((pred == y).float().mean()), True


def nrm(z):
    return float(z.norm(dim=1).mean())


@torch.no_grad()
def cells_on(net, res, X, y, n_out, xi, v, i, j):
    u = run_layers(net, 1, i - 1, X, res)
    fb = (lambda z: z) if v == 'rep' else (lambda z: u + 1.0 * z)
    B = lambda h: run_layers(net, i, j, h, res)
    z1 = B(u)
    out = {}
    # plain loop
    plain = [z1]
    for _ in range(7):
        plain.append(B(fb(plain[-1])))
    for eta in ETAS:
        if eta == 1.0:
            zs = plain
        else:
            zs = [z1]
            for _ in range(7):
                zs.append((1.0 - eta) * zs[-1] + eta * B(fb(zs[-1])))
        for T in TS:
            a, fin = accuracy(head(net, j, zs[T - 1], res), y, n_out)
            out[('damped', eta, T)] = dict(acc=a, fin=fin, znorm=[nrm(z) for z in zs[:T]])
    unit = xi / xi.norm(dim=1, keepdim=True)
    for T in TS:
        s = plain[0]
        for t in range(1, T):
            s = s + plain[t]
        zbar = s / T
        a, fin = accuracy(head(net, j, zbar, res), y, n_out)
        out[('avg', None, T)] = dict(acc=a, fin=fin, zbar_norm=nrm(zbar))
        mv = (plain[T - 1] - z1).norm(dim=1, keepdim=True)
        zn = z1 + mv * unit
        a, fin = accuracy(head(net, j, zn, res), y, n_out)
        out[('noise', None, T)] = dict(acc=a, fin=fin, znoise_norm=nrm(zn), move_norm=float(mv.mean()))
    return out


def parse_seeds(s):
    a, b = s.split('-')
    return list(range(int(a), int(b) + 1))


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    args = list(argv[1:])
    name = args.pop(0)
    seeds, nets_dir = TUNE + FINAL, os.path.join(ROOT, 'results', 't1_nets')
    test_on_tune = '--test-on-tune' in args
    if '--seeds' in args:
        seeds = parse_seeds(args[args.index('--seeds') + 1])
    if '--nets' in args:
        nets_dir = args[args.index('--nets') + 1]
    rec = recipes()
    outp = os.path.join(HERE, f'{name}.jsonl')
    have = set()
    if os.path.exists(outp):
        with open(outp) as f:
            have = {(r['arch'], r['task'], r['seed']) for r in map(json.loads, f) if r.get('kind') == 'base'}
    fo = open(outp, 'a', buffering=1)
    t0 = time.time()
    for arch in ARCHS:
        for task in TASKS:
            for s in seeds:
                if (arch, task, s) in have:
                    continue
                D = C.TASKS[task](s)
                lr, st = rec[(arch, task)]
                net = make(arch, D, s)
                net.load_state_dict(torch.load(os.path.join(nets_dir, f'{arch}_{task}_s{s}_lr{lr}_st{st}.pt'),
                                               weights_only=True))
                res = arch == 'res64'
                read_test = (s not in TUNE) or test_on_tune
                g = torch.Generator().manual_seed(110_000 + s)
                xi_v = torch.randn(len(D['Xva']), 64, generator=g)
                xi_t = torch.randn(len(D['Xte']), 64, generator=g) if read_test else None
                with torch.no_grad():
                    bva = accuracy(net(D['Xva']), D['yva'], D['n_out'])[0]
                    bte = accuracy(net(D['Xte']), D['yte'], D['n_out'])[0] if read_test else None
                for v in VARS:
                    for (i, j) in PAIRS:
                        cv = cells_on(net, res, D['Xva'], D['yva'], D['n_out'], xi_v, v, i, j)
                        ct = cells_on(net, res, D['Xte'], D['yte'], D['n_out'], xi_t, v, i, j) if read_test else None
                        for key, a in cv.items():
                            m, eta, T = key
                            row = dict(kind='cell', arch=arch, task=task, seed=s, variant=v, i=i, j=j, T=T, method=m,
                                       eta=eta, val=a['acc'], finite_val=a['fin'])
                            b = ct[key] if read_test else a
                            row['test'] = ct[key]['acc'] if read_test else None
                            row['zset'] = 'test' if read_test else 'val'
                            for k in ('znorm', 'zbar_norm', 'znoise_norm', 'move_norm'):
                                if k in b:
                                    row[k] = b[k]
                            fo.write(json.dumps(row) + '\n')
                fo.write(json.dumps(dict(kind='base', arch=arch, task=task, seed=s, base_val=bva, base_test=bte,
                                         n_val=len(D['yva']), n_test=len(D['yte']))) + '\n')
                print('zs', arch, task, s, round(time.time() - t0, 1), flush=True)
    fo.close()
    print('EXIT rerun_zs 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
