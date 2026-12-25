"""T1.1 zero-shot loops on trained bases (final seeds 0-9, every configuration, no selection).
Usage: t1_zs.py <worker> <n_workers> [arch ...]

rep and add (alpha = 1) for the 6 pairs (2 <= i < j <= 5) at T in {2, 3, 4, 8}; lin and mlp with a random
frozen path (path_init='random', seed s) for the 10 pairs at T in {2, 3}. Rows: val and test accuracy of
the looped net, of the base, and the fixed-point ratio |z_2 - z_1| / |z_1| on test inputs (mean over
inputs of the per-input ratio of Euclidean norms; z_1 = output of layer j after pass 1, z_2 after pass 2).
Writes results/t1_zs.jsonl.
"""
import time

import tcommon as T
from tcommon import C
import t1_lib as L

SCRIPT = 't1_zs.py'
ZS = [('rep', t) for t in (2, 3, 4, 8)] + [('add', t) for t in (2, 3, 4, 8)] + \
     [('lin', t) for t in (2, 3)] + [('mlp', t) for t in (2, 3)]


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    w, n = int(argv[1]), int(argv[2])
    archs = list(argv[3:]) or L.ARCHS
    rec = T.Recorder('t1_zs', L.code_paths(SCRIPT))
    have = {(r['arch'], r['task'], r['seed']) for r in L.read_rows('t1_zs') if r.get('variant') == 'none'}
    recipes = L.base_recipes()
    items = [(a, t, s) for a in archs for t in L.TASKS for s in L.FINAL]
    for k, (arch, task, s) in enumerate(items):
        if k % n != w or (arch, task, s) in have:
            continue
        t0 = time.time()
        D = L.data(task, s)
        lr, st = recipes[(arch, task)]
        base = L.load_base(arch, task, s, lr, st)
        bva, _ = L.evaluate(base, D['Xva'], D['yva'], D['n_out'])
        bte, _ = L.evaluate(base, D['Xte'], D['yte'], D['n_out'])
        common = dict(arch=arch, task=task, seed=s, base_lr=lr, base_steps=st, base_val=bva, base_test=bte)
        for variant, Tp in ZS:
            for (i, j) in L.pairs(variant):
                try:
                    if variant in ('rep', 'add'):
                        m = T.Looped(base, i, j, Tp, variant, alpha0=1.0 if variant == 'add' else None, seed=s)
                        pinit = 'n/a' if variant == 'rep' else 'alpha0=1'
                    else:
                        m = T.Looped(base, i, j, Tp, variant, path_init='random', seed=s)
                        pinit = 'random'
                    va, fva = L.evaluate(m, D['Xva'], D['yva'], D['n_out'])
                    te, fte = L.evaluate(m, D['Xte'], D['yte'], D['n_out'])
                    ratio, nzero, rfin = L.fixed_point_ratio(m, D['Xte'])
                    rec.write(**common, variant=variant, i=i, j=j, T=Tp, path_init=pinit, val=va, finite_val=fva,
                              test=te, finite_test=fte, ratio=ratio, ratio_n_zero=nzero, ratio_finite=rfin,
                              params=L.n_params(m), macs=m.macs())
                except Exception as e:
                    rec.write(**common, variant=variant, i=i, j=j, T=Tp, error=f'{type(e).__name__}: {e}')
        # the base row last: its presence marks the item complete
        rec.write(**common, variant='none', i=None, j=None, T=1, val=bva, test=bte, params=L.n_params(base),
                  macs=T.plain_macs(base), item_s=round(time.time() - t0, 2))
        print('zs', arch, task, s, round(time.time() - t0, 1), 's', flush=True)
    print('EXIT zs 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
