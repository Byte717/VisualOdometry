"""T4b fresh-seed confirmation of HT13 (SPEC.md "What would change the conclusions": a WORKS on the standard tasks
is checked on fresh seeds 10-19). Decided after HT13 was marked WORKS on seeds 0-9.

The T2 `sc-loop` picks (mlp64, same configuration and recipe as the seeds 0-9 finals, re-derived with
t2_run.stage1_pick / stage2_pick) are trained with t2_lib on seeds 10-19, exactly as t2_run.run_one does.
- planted and global: T2 recorded these fresh-seed runs (results/t2_fresh_mlp64_s*.jsonl); the rebuilt run must
  equal the recorded val, test, train accuracy and divergence flag exactly (built-in check).
- digits2 and digits10: T2 did not run fresh seeds there, so these are new runs (no recorded row to compare).
Each net is then probed with t4ab_cut.probes (test accuracy at T = 1, T_train - 1, T_train, T_train + 1,
T_train + 3, and the other T4b probes). A diverged net (non-finite outputs) scores chance at every T, as in T2.

Usage (from code/): t4ab_fresh.py      Writes results/t4ab_fresh.jsonl; weights in results/t4ab_nets/.
"""
import glob
import json
import os
import time

import torch

import tcommon as T
from tcommon import C
import t1_lib as L
import t2_lib as L2
import t2_run
import t4ab_cut as X

SCRIPT = 't4ab_fresh.py'
NAME = 't4ab_fresh'


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    here = os.path.dirname(os.path.abspath(__file__))
    rec = T.Recorder(NAME, X.code_paths() + [os.path.join(here, SCRIPT), os.path.join(here, 't4ab_cut.py')])
    have = {(r['task'], r['seed']) for r in L.read_rows(NAME) if 'error' not in r}
    fresh = []
    for p in sorted(glob.glob(os.path.join(T.RESULTS, 't2_fresh_mlp64_s*.jsonl'))):
        with open(p) as f:
            fresh += [json.loads(l) for l in f if l.strip()]
    os.makedirs(X.NETS, exist_ok=True)
    for task in L2.TASKS:
        cfg = t2_run.stage1_pick('mlp64', task)
        lr, st = t2_run.stage2_pick('mlp64', task, 'loop')
        for s in L2.FRESH_SEEDS:
            if (task, s) in have:
                continue
            t0 = time.time()
            hit = [r for r in fresh if r['task'] == task and r['arm'] == 'loop' and r['seed'] == s]
            assert len(hit) <= 1
            row = hit[0] if hit else None
            if row is not None:
                assert row['cfg'] == L2.cfg_key(cfg) and (row['lr'], row['steps']) == (lr, st), (task, s)
            common = dict(source='T2', arm='sc-loop', arch='mlp64', task=task, seed=s, variant=cfg[0], i=cfg[1],
                          j=cfg[2], T_train=cfg[3], lr=lr, steps=st, recorded=row is not None,
                          rec_val=None if row is None else row['val'], rec_test=None if row is None else row['test'])
            try:
                D = L.data(task, s)
                m = L2.make_loop(D, 64, cfg, s)
                init = X.path_norms(m)
                res, div = L2.train(m, D['Xtr'], D['ytr'], D['n_out'], s, st, lr, evals=(),
                                    eval_fn=L2.eval_fn_for(D, True))
                r, div_by = res[st]
                out = dict(common, val=r['val'], test=r['test'], train=r['train'], diverged=bool(div_by),
                           diverged_step=div, init_path=init, params=L.n_params(m),
                           path_params=int(sum(p.numel() for p in m.path_parameters())), macs=m.macs(),
                           macs_T1=m.macs(1), train_macs=3 * m.macs() * 64 * st)
                if row is not None:
                    out['match'] = bool(r['val'] == row['val'] and r['test'] == row['test'] and r['train'] == row['train']
                                        and bool(div_by) == bool(row['diverged']))
                else:
                    out['match'] = None
                use = out['match'] is not False
                if use:
                    out['path'] = X.path_norms(m)
                    out.update(X.probes(m, D, cfg[3]))
                    out['test_T_train_eq_run'] = out['test_by_T'][str(cfg[3])] == r['test']
                    torch.save(m.state_dict(), os.path.join(X.NETS, f'T2fresh_sc-loop_{task}_s{s}.pt'))
                out['seconds'] = round(time.time() - t0, 2)
                rec.write(**out)
                print('fresh', task, s, out['match'], out['seconds'], 's', flush=True)
            except Exception as e:  # recorded, never silently dropped
                rec.write(**common, error=f'{type(e).__name__}: {e}')
                print('ERROR', task, s, repr(e), flush=True)
    print('EXIT fresh 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
