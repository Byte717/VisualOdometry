"""E8a repair after review round 1 (verify/E8a_r1/REVIEW.md): two exploratory runs, NOT pre-registered.

Neither run changes a pre-registered verdict. Both reuse the builder's own E8a code path (e8a_run.py), so they
also cross-check the reviewer's independent reimplementation (verify/E8a_r1/rerun.py, adam_edge.py).

  e8a_r1_run.py adamedge   Review item N2. The SPEC's AdamW lr grid {3e-4, 1e-3, 3e-3} put every pick at an edge.
                           One step past the edge: digits10 and global at lr 1e-2 with the full AdamW decay grid
                           (a_T 1, 0.7, 0.3, 0.03; lambda from e8a_run.adam_grid), final and tuning seeds; planted
                           at lr 1e-4, lambda 0, tuning seeds only (val). Same trainer, measurement and arms as
                           e8a_run.py (run_nets / measure). Tuning-seed rows carry val only.
                           -> results/e8a_r1_adamedge.jsonl
  e8a_r1_run.py proj <tasks>  Review item N3. Retrain the SGD nets of the E8a grid (final seeds 0-9, all 9 decays)
                           with the builder's trainer (train_record_opt + sgd_maker, bit-identical to E7a's) and
                           measure, per layer, the projection of W on W_0 in two metrics and against a placebo
                           start W_0' (the init of seed + 1000):
                             c_kfac      = <B W A, B W_0 A> / |B W_0 A|^2 (fp32-rounded, as e8a_run.measure)
                             c_plain     = <W, W_0> / |W_0|^2
                             c_kfac_plc  = <B W A, B W_0' A> / |B W_0' A|^2
                             c_plain_plc = <W, W_0'> / |W_0'|^2
                           Also checks that dense test, val and c_kfac equal the E8a records exactly.
                           -> results/e8a_r1_proj.jsonl
Run from code/: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -W ignore::UserWarning e8a_r1_run.py ...
Resume: nets already in the output file are skipped.
"""
import json
import os
import time
import traceback

import numpy as np
import torch

import common as C
import e8a_run as R
from e6c_kfac import picked_recipes, sqrt_pair

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_PATHS = R.CODE_PATHS + [os.path.join(HERE, 'e8a_r1_run.py')]
EDGE_LR = {'digits10': 1e-2, 'global': 1e-2}  # picked 3e-3 = top edge of the SPEC grid
EDGE_LR_LOW = {'planted': 1e-4}  # picked 3e-4 = bottom edge of the SPEC grid
PLACEBO_OFFSET = 1000


def cmd_adamedge():
    rec = C.Recorder('e8a_r1_adamedge', CODE_PATHS)
    print('code', rec.code, flush=True)
    jobs = []
    for task, lr in EDGE_LR_LOW.items():
        _, T, _ = picked_recipes()[task]
        base = dict(task=task, opt='adamw', decay_id='aT1', lam=0.0, lr=lr, steps=T, stage='edge_lr_tune',
                    a_T=1.0, a_T_spec=1.0, a_T_target=1.0, exploratory=True)
        for s in R.TUNE:
            jobs.append((base, s, R.adamw_maker(lr, 0.0), 1.0))
    for task, lr in EDGE_LR.items():
        _, T, _ = picked_recipes()[task]
        for did, lam, a_T, tg in R.adam_grid(task, lr):
            base = dict(task=task, opt='adamw', decay_id=did, lam=lam, lr=lr, steps=T, stage='edge_grid', a_T=a_T,
                        a_T_spec=R.aT_adamw(lr, lam, T), a_T_target=tg, exploratory=True)
            for s in R.TUNE + R.FINAL:  # tuning seeds first: the lr comparison needs only their val
                jobs.append((base, s, R.adamw_maker(lr, lam), a_T))
    return R.run_nets(rec, jobs)


def e8a_sgd_nets():
    out = {}
    for name in ('e8a_sgd_a', 'e8a_sgd_b'):
        for r in C.read_jsonl(name):
            if r['kind'] == 'net' and 'error' not in r:
                out[(r['task'], r['decay_id'], r['seed'])] = r
    return out


def proj(Ws, W0s, metric):
    """Per layer (c_kfac fp32-rounded as in e8a_run.measure, c_plain)."""
    ck, cp = [], []
    for l, (W, W0) in enumerate(zip(Ws, W0s)):
        (A, _), (B, _) = metric[l]
        K0 = B @ W0 @ A
        KW = B @ W @ A
        den = float((K0 * K0).sum())
        ck.append(float(np.float32(float((KW * K0).sum()) / den)) if den > 0 else 0.0)
        cp.append(float((W * W0).sum()) / float((W0 * W0).sum()))
    return ck, cp


def cmd_proj(tasks):
    rec = C.Recorder('e8a_r1_proj', CODE_PATHS)
    print('code', rec.code, flush=True)
    old = e8a_sgd_nets()
    done = set()
    with open(rec.path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done.add((r['task'], r['decay_id'], r['seed']))
    n_err = 0
    for task in tasks:
        eta, T, _ = picked_recipes()[task]
        for did, lam, a_T, tg in R.sgd_grid(task):
            for s in R.FINAL:
                if (task, did, s) in done:
                    continue
                base = dict(kind='proj', task=task, opt='sgd', decay_id=did, lam=lam, lr=eta, steps=T, a_T=a_T,
                            seed=s, placebo_seed=s + PLACEBO_OFFSET, exploratory=True)
                t0 = time.time()
                try:
                    D = C.TASKS[task](s)
                    m, W0, Sh, Sg = R.train_record_opt(D, [64] * 5, T, s, R.sgd_maker(eta, lam))
                    va, _ = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])
                    te, _ = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])
                    plc = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=s + PLACEBO_OFFSET)
                    with torch.no_grad():
                        Ws = [L.weight.detach().double() for L in m.layers]
                        W0d = [w.double() for w in W0]
                        P0 = [L.weight.detach().double() for L in plc.layers]
                        metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
                        ck, cp = proj(Ws, W0d, metric)
                        ckp, cpp = proj(Ws, P0, metric)
                    o = old.get((task, did, s))
                    row = dict(base, val=va, test=te, c_kfac=ck, c_plain=cp, c_kfac_plc=ckp, c_plain_plc=cpp,
                               e8a_found=o is not None,
                               equal_test=(o is not None and o['test'] == te),
                               equal_val=(o is not None and o['val'] == va),
                               equal_c=(o is not None and o.get('c') == ck),
                               dense_collapsed=te < {'digits10': 0.1, 'planted': 0.5, 'global': 0.5}[task] + 0.10,
                               total_s=round(time.time() - t0, 2))
                except Exception as e:  # recorded, not hidden
                    n_err += 1
                    rec.write(**base, error=repr(e), tb=traceback.format_exc())
                    print('ERROR', task, did, s, repr(e), flush=True)
                    continue
                rec.write(**row)
                print(task, did, s, 'test', round(te, 4), 'eq', row['equal_test'], row['equal_val'], row['equal_c'],
                      'c_kfac', round(float(np.median(ck[:5])), 3), 'c_plain', round(float(np.median(cp[:5])), 3),
                      'plc', round(float(np.median(ckp[:5])), 3), 't', row['total_s'], flush=True)
    print('errors', n_err, flush=True)
    return n_err


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cmd = argv[1]
    if cmd == 'adamedge':
        rc = 1 if cmd_adamedge() else 0
    elif cmd == 'proj':
        rc = 1 if cmd_proj(argv[2].split(',')) else 0
    else:
        raise SystemExit(f'unknown command {cmd}')
    print('EXIT', rc, flush=True)
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
