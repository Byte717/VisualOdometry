"""T4a exploratory diagnostic (not pre-registered; decided after the HT11 table): the direction of the plain loop's
move. For each T1 zero-shot rep / add cell (plain loop, eta = 1) on the cached final-seed bases (mlp64, res64),
on test: mean over examples of
  cos_move = cos(z_T - z_1, z_1)   (+1: the loop only lengthens z_1; -1: only shortens it; 0: a sideways move)
  cos_zT   = cos(z_T, z_1)
  par_frac = |component of z_T - z_1 along z_1| / |z_T - z_1|
Examples with |z_1| = 0 or |z_T - z_1| = 0 are excluded and counted. Matched noise (T4a) moves z_1 by the same
length in a random direction, for which cos_move is close to 0 in 64 dimensions.

Usage (from code/): t4ab_cos.py      Writes results/t4ab_cos.jsonl (one row per arch, task, seed, cell).
"""
import time

import torch

import tcommon as T
from tcommon import C
import t1_lib as L
import t4ab_zs as Z

SCRIPT = 't4ab_cos.py'
NAME = 't4ab_cos'


@torch.no_grad()
def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = T.Recorder(NAME, L.code_paths(SCRIPT, 't4ab_zs.py'))
    have = {(r['arch'], r['task'], r['seed']) for r in L.read_rows(NAME) if r.get('kind') == 'done'}
    recipes = L.base_recipes()
    for arch in Z.ARCHS:
        for task in L.TASKS:
            for s in L.FINAL:
                if (arch, task, s) in have:
                    continue
                t0 = time.time()
                D = L.data(task, s)
                base = L.load_base(arch, task, s, *recipes[(arch, task)])
                X = D['Xte']
                for variant in Z.VARIANTS:
                    for (i, j) in L.pairs(variant):
                        m = T.Looped(base, i, j, Z.TMAX, variant, alpha0=1.0 if variant == 'add' else None, seed=s)
                        u = Z.pre(base, i, X)
                        zs = [Z.block(base, i, j, u)]
                        for _ in range(1, Z.TMAX):
                            zs.append(Z.block(base, i, j, m.feedback(u, zs[-1])))
                        z1 = zs[0]
                        n1 = z1.norm(dim=1)
                        for Tp in Z.TS:
                            mv = zs[Tp - 1] - z1
                            nm = mv.norm(dim=1)
                            ok = (n1 > 0) & (nm > 0)
                            dot = (mv * z1).sum(1)
                            cos_move = dot[ok] / (nm[ok] * n1[ok])
                            nz = zs[Tp - 1].norm(dim=1)
                            ok2 = (n1 > 0) & (nz > 0)
                            cos_zT = (zs[Tp - 1] * z1).sum(1)[ok2] / (nz[ok2] * n1[ok2])
                            rec.write(kind='cell', arch=arch, task=task, seed=s, variant=variant, i=i, j=j, T=Tp,
                                      cos_move=float(cos_move.mean()), par_frac=float(cos_move.abs().mean()),
                                      cos_zT=float(cos_zT.mean()), n_excluded=int((~ok).sum()), n=len(X))
                rec.write(kind='done', arch=arch, task=task, seed=s, item_s=round(time.time() - t0, 2))
                print('cos', arch, task, s, round(time.time() - t0, 1), flush=True)
    print('EXIT cos 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
