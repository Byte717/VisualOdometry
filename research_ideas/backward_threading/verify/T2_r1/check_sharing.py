"""Reviewer check (T2 round 1): (a) the 2000-step point read inside a 4000-step run equals a separate 2000-step
run (own training loop from rerun.py) for three stage-2 rows, one of which diverged later (step 3487);
(b) the builder's cross-phase identity claims: stage-2 loop rows vs stage-1 rows (12/12) and frontier width-64
rows vs final rows (55/55). Writes check_sharing.jsonl in this folder.

Run (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python check_sharing.py
"""
import json
import os

import rerun as R
from recompute import load

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argc: int, *argv: str) -> int:
    R.C.setup(1)
    out = open(os.path.join(HERE, 'check_sharing.jsonl'), 'a', buffering=1)
    s2 = load('t2_stage2_mlp64_s*.jsonl')
    cases = [('global', 'loop', 0.1, 100), ('digits2', 'plain-same', 0.03, 101), ('planted', 'plain-flop', 0.01, 102)]
    ok_all = True
    for task, arm, lr, seed in cases:
        r = next(x for x in s2 if x['task'] == task and x['arm'] == arm and x['lr'] == lr and x['seed'] == seed
                 and x['steps'] == 2000)
        D = R.data(task, seed)
        m = R.build(D, 'loop' if arm == 'loop' else 'plain', 64, r['depth'], r['cfg'], seed)
        res, div = R.run(D, m, seed, lr, 2000, [], False)
        g = res[2000]
        ok = (g['val'], g['train'], div) == (r['val'], r['train'], None)
        ok_all &= ok
        out.write(json.dumps(dict(check='separate_2000_vs_shared', task=task, arm=arm, lr=lr, seed=seed,
                                  val_sep=g['val'], val_shared=r['val'], train_sep=g['train'], train_shared=r['train'],
                                  div_sep=div, ok=ok)) + '\n')
        print('step sharing', task, arm, lr, seed, ok, flush=True)
    # cross-phase identities
    s1 = load('t2_stage1_mlp64_s*.jsonl')
    n = k = 0
    for r in s2:
        if r['arm'] != 'loop':
            continue
        for q in s1:
            if (q['task'], q['cfg'], q['seed'], q['lr'], q['steps']) == (r['task'], r['cfg'], r['seed'], r['lr'], r['steps']):
                n += 1
                k += (q['val'], q['train']) == (r['val'], r['train'])
    fin = load('t2_final_mlp64_s*.jsonl')
    fr = [r for r in load('t2_frontier_mlp64_s*.jsonl') if r['width'] == 64]
    m_ = j_ = 0
    for r in fr:
        for f in fin:
            if (f['task'], f['seed'], f['lr'], f['steps']) != (r['task'], r['seed'], r['lr'], r['steps']):
                continue
            if (r['arm'] == 'loop' and f['arm'] == 'loop' and f['cfg'] == r['cfg']) or \
                    (r['arm'] == 'plain' and f['arm'] != 'loop' and f['depth'] == r['depth']):
                m_ += 1
                j_ += (f['val'], f['test'], f['train']) == (r['val'], r['test'], r['train'])
    out.write(json.dumps(dict(check='cross_phase', stage2_vs_stage1=[k, n], frontier_vs_final=[j_, m_])) + '\n')
    print(f'stage-2 loop rows == stage-1 rows: {k}/{n}; frontier width 64 == final: {j_}/{m_}', flush=True)
    print('ALL_OK' if ok_all and k == n and j_ == m_ else 'NOT_OK', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
