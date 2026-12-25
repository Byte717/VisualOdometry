"""T4a (SPEC_T4.md): zero-shot loops with damping, averaging, and a matched-noise control. No training.

Usage (from code/): t4ab_zs.py <worker> <n_workers> [arch ...]

Nets: the cached T1 bases (results/t1_nets/), archs mlp64 and res64, tasks planted, global, digits2, digits10,
final seeds 0-9 (val and test) and tuning seeds 100-102 (val only), each at its T1 base recipe
(t1_lib.base_recipes()). Every loaded base is checked against its T1 base row (results/t1_base.jsonl): val and
test for final seeds, val for tuning seeds (T1 did not read test there). A mismatch stops the script (exit 3).

Cells: T1's zero-shot rep / add set: variant in {rep, add} (add: alpha = 1, built exactly as in t1_zs.py),
the 6 pairs 2 <= i < j <= 5 (t1_lib.pairs), T in {2, 3, 4, 8}.

Symbols. u = input of hidden layer i (output of layers 1..i-1); B = layers i..j; c(u, z) = the variant's
feedback (tcommon.Looped.feedback: rep z, add u + alpha z); z_1 = B(u). The rest of the net (layers j+1..5 and the
output layer) is applied to whatever z is handed on. Three ways to loop (SPEC_T4 T4a):
  damped, eta in {1, 0.5, 0.25, 0.1}: z_{t+1} = (1 - eta) z_t + eta B(c(u, z_t)), t = 1..T-1; z_T handed on.
      eta = 1 is T1's plain loop; built-in check: its val and test accuracy must equal the T1 zero-shot rows
      (results/t1_zs.jsonl) exactly for every cell and final seed, else the script stops (exit 3).
  avg:   the plain loop (eta = 1); zbar = (1/T) sum_{t=1..T} z_t handed on.
  noise: z_noise = z_1 + |z_T - z_1| xi / |xi| per example (Euclidean norms per example), z_T from the plain loop,
      xi ~ N(0, I) of shape (examples, width of layer j). The generator is torch.Generator().manual_seed(110000 + seed),
      re-seeded for every cell, so every cell of a seed gets the same xi; val is drawn first, then test from the
      same stream.
Per cell we also record the mean over examples of |z_t| (Euclidean norm of the layer-j state after pass t, for
the iterate that is handed on: damped z_t; for avg and noise the plain-loop z_t) for t = 1..T, on test for final
seeds and on val for tuning seeds (no test read there).

The loop is computed here on top of tcommon.Looped (its .feedback and tcommon.phi); Looped itself is not changed.
The damped / averaged / noise variants change only elementwise operations, so MACs per example are recorded as
Looped.macs(T) (matched noise needs the plain loop's z_T, so its cost is that of the loop too).

Rows (results/t4ab_zs.jsonl): one per (arch, task, seed, variant, i, j, T, method, eta); then one 'base' row per
(arch, task, seed), written last, marking the item complete.
"""
import time

import torch

import tcommon as T
from tcommon import C
import t1_lib as L

SCRIPT = 't4ab_zs.py'
ARCHS = ['mlp64', 'res64']
VARIANTS = ['rep', 'add']
TS = [2, 3, 4, 8]
ETAS = [1.0, 0.5, 0.25, 0.1]
TMAX = max(TS)
NOISE_SEED0 = 110_000
NAME = 't4ab_zs'


def pre(base, i, x):
    h = x
    for k in range(1, i):
        h = T.phi(base, k, h)
    return h


def block(base, i, j, z):
    for k in range(i, j + 1):
        z = T.phi(base, k, z)
    return z


def head(base, j, z):
    h = z
    for k in range(j + 1, T.n_hidden(base) + 1):
        h = T.phi(base, k, h)
    out = base.layers[-1](h)
    return out.squeeze(-1) if out.shape[-1] == 1 else out


def acc_of(out, y, n_out):
    """t1_lib.evaluate on a precomputed output (same accuracy rule, chance if any output is non-finite)."""
    return L.evaluate(lambda _x: out, None, y, n_out)


def mean_norm(z):
    return float(z.norm(dim=1).mean())


@torch.no_grad()
def eval_set(base, m, X, y, n_out, xi):
    """All methods for one (variant, pair) on one evaluation set. Returns {(method, eta, T): dict}."""
    i, j = m.i, m.j
    u = pre(base, i, X)
    z1 = block(base, i, j, u)
    res, plain = {}, None
    for eta in ETAS:
        zs, z = [z1], z1
        for _ in range(1, TMAX):
            bz = block(base, i, j, m.feedback(u, z))
            z = (1.0 - eta) * z + eta * bz
            zs.append(z)
        if eta == 1.0:
            plain = zs
        for Tp in TS:
            a, fin = acc_of(head(base, j, zs[Tp - 1]), y, n_out)
            res[('damped', eta, Tp)] = dict(acc=a, finite=fin, znorm=[mean_norm(zz) for zz in zs[:Tp]])
    xi_unit = xi / xi.norm(dim=1, keepdim=True)
    for Tp in TS:
        zbar = torch.stack(plain[:Tp]).mean(0)
        a, fin = acc_of(head(base, j, zbar), y, n_out)
        res[('avg', None, Tp)] = dict(acc=a, finite=fin, znorm=[mean_norm(zz) for zz in plain[:Tp]],
                                      zbar_norm=mean_norm(zbar))
        move = (plain[Tp - 1] - z1).norm(dim=1, keepdim=True)
        zn = z1 + move * xi_unit
        a, fin = acc_of(head(base, j, zn), y, n_out)
        res[('noise', None, Tp)] = dict(acc=a, finite=fin, znorm=[mean_norm(zz) for zz in plain[:Tp]],
                                        znoise_norm=mean_norm(zn), move_norm=float(move.mean()))
    return res


def t1_base_row(rows, arch, task, seed, lr, steps):
    kinds = ('final',) if seed in L.FINAL else ('tune', 'tune-e6a')
    hit = [r for r in rows if r.get('kind') in kinds and r['arch'] == arch and r['task'] == task
           and r.get('seed') == seed and r['lr'] == lr and r['steps'] == steps]
    if len(hit) != 1:
        raise RuntimeError(f'expected one T1 base row for {arch} {task} {seed} {lr} {steps}, got {len(hit)}')
    return hit[0]


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    w, n = int(argv[1]), int(argv[2])
    archs = list(argv[3:]) or ARCHS
    rec = T.Recorder(NAME, L.code_paths(SCRIPT))
    have = {(r['arch'], r['task'], r['seed']) for r in L.read_rows(NAME) if r.get('kind') == 'base'}
    recipes = L.base_recipes()
    base_rows = L.read_rows('t1_base')
    zs_rows = {}
    for r in L.read_rows('t1_zs'):
        if r.get('variant') in VARIANTS and r['arch'] in archs:
            zs_rows[(r['arch'], r['task'], r['seed'], r['variant'], r['i'], r['j'], r['T'])] = r
    items = [(a, t, s) for a in archs for t in L.TASKS for s in L.TUNE + L.FINAL]
    n_checked = n_eq = 0
    for k, (arch, task, s) in enumerate(items):
        if k % n != w or (arch, task, s) in have:
            continue
        t0 = time.time()
        final = s in L.FINAL
        D = L.data(task, s)
        lr, st = recipes[(arch, task)]
        base = L.load_base(arch, task, s, lr, st)
        bva, _ = L.evaluate(base, D['Xva'], D['yva'], D['n_out'])
        bte = L.evaluate(base, D['Xte'], D['yte'], D['n_out'])[0] if final else None
        br = t1_base_row(base_rows, arch, task, s, lr, st)
        base_ok = (bva == br['val']) and ((not final) or bte == br['test'])
        common = dict(arch=arch, task=task, seed=s, role='final' if final else 'tune', base_lr=lr, base_steps=st,
                      base_val=bva, base_test=bte, n_val=len(D['yva']), n_test=len(D['yte']) if final else None)
        if not base_ok:
            rec.write(kind='error', **common, error='base accuracy differs from its T1 base row',
                      t1_val=br['val'], t1_test=br.get('test'))
            print('STOP: base mismatch', arch, task, s, flush=True)
            return 3
        g = torch.Generator().manual_seed(NOISE_SEED0 + s)
        w_noise = base.layers[0].out_features  # all hidden widths are 64 here; checked per pair below
        xi_val = torch.randn(len(D['Xva']), w_noise, generator=g)
        xi_te = torch.randn(len(D['Xte']), w_noise, generator=g) if final else None
        for variant in VARIANTS:
            for (i, j) in L.pairs(variant):
                try:
                    m = T.Looped(base, i, j, TMAX, variant, alpha0=1.0 if variant == 'add' else None, seed=s)
                    assert base.layers[j - 1].out_features == w_noise
                    rv = eval_set(base, m, D['Xva'], D['yva'], D['n_out'], xi_val)
                    rt = eval_set(base, m, D['Xte'], D['yte'], D['n_out'], xi_te) if final else None
                    for key in rv:
                        method, eta, Tp = key
                        a = rv[key]
                        row = dict(kind='cell', **common, variant=variant, i=i, j=j, T=Tp, method=method, eta=eta,
                                   path_init='n/a' if variant == 'rep' else 'alpha0=1',
                                   val=a['acc'], val_correct=int(round(a['acc'] * len(D['yva']))),
                                   finite_val=a['finite'], params=L.n_params(m), macs=m.macs(Tp), steps=0,
                                   train_macs=0, noise_seed=NOISE_SEED0 + s if method == 'noise' else None)
                        src = rt if final else rv
                        b = src[key]
                        row['znorm_set'] = 'test' if final else 'val'
                        row['znorm'] = b['znorm']
                        for extra in ('zbar_norm', 'znoise_norm', 'move_norm'):
                            if extra in b:
                                row[extra] = b[extra]
                        if final:
                            row.update(test=b['acc'], test_correct=int(round(b['acc'] * len(D['yte']))),
                                       finite_test=b['finite'])
                        else:
                            row['test'] = None
                        row['diverged'] = not (a['finite'] and (b['finite'] if final else True))
                        if final and method == 'damped' and eta == 1.0:
                            z = zs_rows.get((arch, task, s, variant, i, j, Tp))
                            if z is None:
                                raise RuntimeError('no T1 zero-shot row for this cell')
                            eq = (row['val'] == z['val']) and (row['test'] == z['test'])
                            row.update(t1_val=z['val'], t1_test=z['test'], t1_check=bool(eq))
                            n_checked += 1
                            n_eq += int(eq)
                            if not eq:
                                rec.write(**row)
                                rec.write(kind='error', **common, variant=variant, i=i, j=j, T=Tp,
                                          error='eta = 1 differs from the T1 zero-shot row')
                                print('STOP: eta=1 check failed', arch, task, s, variant, i, j, Tp, flush=True)
                                return 3
                        rec.write(**row)
                except Exception as e:  # recorded, never silently dropped
                    rec.write(kind='error', **common, variant=variant, i=i, j=j, error=f'{type(e).__name__}: {e}')
                    print('ERROR', arch, task, s, variant, i, j, repr(e), flush=True)
        rec.write(kind='base', **common, base_check=bool(base_ok), t1_base_val=br['val'], t1_base_test=br.get('test'),
                  params=L.n_params(base), macs=T.plain_macs(base), item_s=round(time.time() - t0, 2))
        print('t4a', arch, task, s, round(time.time() - t0, 1), 's', f'eta1 checks {n_eq}/{n_checked}', flush=True)
    print(f'EXIT t4a worker {w} 0 (eta=1 checks equal {n_eq}/{n_checked})', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
