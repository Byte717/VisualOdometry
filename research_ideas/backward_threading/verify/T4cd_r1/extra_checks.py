"""Review T4cd round 1: extra checks of claims and confounds.

Usage (from this folder):
  extra_checks.py kswap     Does a trained T4c loop ignore the K input? Builder's saved final nets (read-only,
                            weights_only=True). On the K = 1-3 test sets, replace the one-hot K by another TRAINED value
                            K' in {1, 2, 3} and run T = K passes: share of predictions unchanged, accuracy. On K = 4-8,
                            replace the never-trained K bit by each trained value K' and compare with the normal input
                            and with the bit zeroed (the builder's 4.6). Rows: kswap.jsonl.
  plain6                    T4d: what if the near-tied best-loop pick had been `lin` (8,749 vs `mlp` 8,851 val answers)?
                            Its plain-param control is plain_d6 (path 4,096 / 4,160 -> 1 extra layer). Stage 2 of plain_d6
                            with the builder's code and stack layout (15 nets), pick with the builder's rule, final seeds
                            0-9 (10-net stack). Rows: plain6.jsonl.
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
from tcommon import C  # noqa: E402
import t3_extrap as E  # noqa: E402
import t4cd_lib as LB  # noqa: E402
import t4cd_extrap as X  # noqa: E402
import t4cd_hard as H  # noqa: E402

CODE = X.CODE + H.CODE + [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py')]


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


@torch.no_grad()
def kswap():
    rec = V.VRec('kswap', CODE)
    data = X.Data()
    rows = [r for r in V.builder('t4cd_extrap') if r['protocol'] in ('final', 'shared')]
    kb = E.N * E.N + E.N          # first index of the one-hot K block
    for r in rows:
        s = r['seed']
        m = E.make_loop(r['variant'], r['i'], r['j'], 3, s, 50)
        m.load_state_dict(torch.load(os.path.join(V.RES, 't4cd_nets', r['net_file']), weights_only=True))
        m.eval()
        out = dict(item='kswap', protocol=r['protocol'], variant=r['variant'], cfg=r['cfg'], opt=r['opt'], lr=r['lr'],
                   steps=r['steps'], seed=s)
        ok = True
        for K in range(1, 9):
            Xin, y = data(s)['test'][K]
            pred = m(Xin, T=K).argmax(-1)
            a0 = float((pred == y).float().mean())
            ok &= (a0 == r[f'test_K{K}'])
            for Kp in (1, 2, 3):
                if Kp == K:
                    continue
                X2 = Xin.clone()
                X2[:, kb:] = 0.0
                X2[:, kb + Kp - 1] = 1.0
                p2 = m(X2, T=K).argmax(-1)
                out[f'K{K}_as{Kp}_same'] = float((p2 == pred).float().mean())
                out[f'K{K}_as{Kp}_acc'] = float((p2 == y).float().mean())
            X0 = Xin.clone()
            X0[:, kb:] = 0.0
            out[f'K{K}_zero_acc'] = float((m(X0, T=K).argmax(-1) == y).float().mean())
            out[f'K{K}_acc'] = a0
        out['reload_ok'] = bool(ok)
        rec.write(**out)
    log(f'kswap: {len(rows)} nets')


def plain6():
    rec = V.VRec('plain6', CODE)
    tasks = H.Tasks()
    d = 6
    keys, metas, kinds, lrs, mods = [], [], [], [], []
    for o, lr in LB.OPT_GRID:
        for s in LB.TUNE:
            keys.append((H.KK, s)); kinds.append(o); lrs.append(lr)
            metas.append(H.meta_plain(d, stage='s2', opt=o, lr=lr, seed=s))
            mods.append(H.make_plain(d, s))
    t0 = time.time()
    H.run_stack(rec, metas, mods, kinds, lrs, keys, tasks, max(LB.STEPS_GRID), LB.STEPS_GRID, read_test=False)
    log(f'plain_d6 stage 2 {time.time() - t0:.0f}s')
    rows = [r for r in V.mine('plain6') if r['stage'] == 's2']
    o, lr, st, tot, table = LB.pick_recipe(LB.totals_from_rows(rows, 5000))
    log(f'plain_d6 pick {o} {lr} {st} val {tot}; table {table[:4]}')
    metas = [H.meta_plain(d, stage='final', opt=o, lr=lr, seed=s, tuning_val_count=tot) for s in LB.FINAL]
    mods = [H.make_plain(d, s) for s in LB.FINAL]
    H.run_stack(rec, metas, mods, [o] * 10, [lr] * 10, [(H.KK, s) for s in LB.FINAL], tasks, st, [st], read_test=True)
    log('plain_d6 final done')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argv[1] == 'kswap':
        kswap()
    elif argv[1] == 'plain6':
        plain6()
    else:
        raise SystemExit('mode')
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
