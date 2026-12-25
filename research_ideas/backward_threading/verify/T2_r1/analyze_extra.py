"""Summaries of the reviewer's extra runs (E1-E6, labelled, not pre-registered) for T2 round 1.

Run (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python analyze_extra.py
Selection inside E1 / E2 / E4 follows the SPEC rule (mean val over tuning seeds 100-102; ties -> fewer steps,
then lower lr). Paired differences use the reimplemented common.paired_ci (recompute.py) and the builder's
loop rows for the same seeds.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from recompute import paired_ci, mark, fmt, load as load_res

HERE = os.path.dirname(os.path.abspath(__file__))
TUNE = [100, 101, 102]


def load(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(HERE, pattern))):
        with open(p) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def grid_pick(rows, metric='val'):
    by = defaultdict(dict)
    for r in rows:
        by[(r['lr'], r['steps'])][r['seed']] = r[metric]
    tab = {k: float(np.mean([v[s] for s in TUNE])) for k, v in by.items() if sorted(v) == TUNE}
    m = max(tab.values())
    best = min([k for k in tab if tab[k] >= m - 1e-6], key=lambda k: (k[1], k[0]))
    return best, tab


def main(argc: int, *argv: str) -> int:
    ex = load('rerun_extra_s*.jsonl')
    ex2 = load('rerun_extra2_s*.jsonl')
    print('# Reviewer extra runs (labelled; not pre-registered)\n')
    picks = {}
    for lab in ('E1_mlp64_planted_flop13', 'E1_mlp32_digits10_flop11', 'E2_mlp64_planted_plain7'):
        q = [r for r in ex if r['label'] == lab + '_tune']
        best, tab = grid_pick(q)
        picks[lab] = list(best)
        print(f'- {lab}: params {q[0]["params"]}, MACs {q[0]["macs"]}; stage-2 pick {best}; grid '
              + ', '.join(f'{k[0]}/{k[1]}: {100 * v:.2f}' for k, v in sorted(tab.items()))
              + f'; diverged runs {len({(r["lr"], r["seed"]) for r in q if r["diverged"]})}/9')
    print('\nPICKS_JSON ' + json.dumps(picks))
    # builder's val tables for comparison (planted mlp64 stage 2, mlp32 digits10 stage 2)
    s2 = load_res('t2_stage2_mlp64_s*.jsonl') + load_res('t2_stage2_mlp32_s*.jsonl')
    for arch, task in (('mlp64', 'planted'), ('mlp32', 'digits10')):
        for arm in ('loop', 'plain-param', 'plain-flop'):
            q = [r for r in s2 if r['arch'] == arch and r['task'] == task and r['arm'] == arm]
            b, tab = grid_pick(q)
            print(f'  builder stage 2 {arch} {task} {arm}: pick {b} val {100 * tab[b]:.2f}')
    # E1 / E2 final comparisons against the builder's loop rows
    if ex2:
        fin = {('mlp64', 'planted'): load_res('t2_final_mlp64_s*.jsonl') + load_res('t2_fresh_mlp64_s*.jsonl'),
               ('mlp32', 'digits10'): load_res('t2_final_mlp32_s*.jsonl') + load_res('t2_fresh_mlp32_s*.jsonl')}
        for lab, key, ctl_old in (('E1_mlp64_planted_flop13', ('mlp64', 'planted'), 'plain-flop'),
                                  ('E1_mlp32_digits10_flop11', ('mlp32', 'digits10'), 'plain-flop'),
                                  ('E2_mlp64_planted_plain7', ('mlp64', 'planted'), 'plain-param')):
            q = {r['seed']: r for r in ex2 if r['label'] == lab + '_final'}
            L = {r['seed']: r for r in fin[key] if r['task'] == key[1] and r['arm'] == 'loop'}
            O = {r['seed']: r for r in fin[key] if r['task'] == key[1] and r['arm'] == ctl_old}
            for name, seeds in (('seeds 0-9', range(10)), ('fresh 10-19', range(10, 20)),
                                ('fresh 10-19 without seed 16', [s for s in range(10, 20) if s != 16])):
                if not all(s in q and s in L for s in seeds):
                    continue
                ci = paired_ci([100 * (L[s]['test'] - q[s]['test']) for s in seeds])
                ci_old = paired_ci([100 * (L[s]['test'] - O[s]['test']) for s in seeds]) if all(s in O for s in seeds) else None
                te = np.mean([100 * q[s]['test'] for s in seeds])
                print(f'- {lab} {name}: control test {te:.2f} (diverged {sum(q[s]["diverged"] for s in seeds)}); '
                      f'loop - control {fmt(ci)} {mark(ci)}'
                      + (f'; builder loop - {ctl_old} on the same seeds {fmt(ci_old)} {mark(ci_old)}' if ci_old else ''))
                if lab.startswith('E1'):
                    ci_x = paired_ci([100 * (q[s]['test'] - O[s]['test']) for s in seeds])
                    print(f'    MAC-closest control - formula control: {fmt(ci_x)}')
    # E3 grid edge
    print('\n## E3 grid edge (val %, mean over tuning seeds)')
    for lab in ('E3_planted_offgrid', 'E3_global_offgrid'):
        for arm in ('loop', 'plain'):
            q = [r for r in ex if r['label'] == lab and r['arm'] == arm]
            tab = defaultdict(list)
            for r in q:
                tab[(r['lr'], r['steps'])].append((r['val'], r['diverged']))
            print(f'- {lab} {arm}: ' + ', '.join(f'{k[0]}/{k[1]}: {100 * np.mean([v for v, _ in x]):.2f}'
                                              f' (div {sum(d for _, d in x)})' for k, x in sorted(tab.items())))
    # E4 capacity at lr 0.003
    print('\n## E4 capacity N = 4000, lr 0.003 (train %, tuning seeds)')
    for arm in ('loop', 'plain'):
        q = [r for r in ex if r['label'] == 'E4_cap4000_lr0.003' and r['arm'] == arm]
        print(f'- {arm}: ' + ' '.join(f'{100 * r["train"]:.2f}' for r in sorted(q, key=lambda r: r['seed']))
              + f'; mean {100 * np.mean([r["train"] for r in q]):.2f}; diverged {sum(r["diverged"] for r in q)}')
    # E5 mlp32 planted loop - plain-same on fresh seeds
    print('\n## E5 mlp32 planted loop - plain-same, fresh seeds 10-19 (test)')
    q = [r for r in ex if r['label'] == 'E5_mlp32_planted_same_fresh']
    A = {r['seed']: r['test'] for r in q if r['arm'] == 'loop'}
    B = {r['seed']: r['test'] for r in q if r['arm'] == 'plain'}
    ci = paired_ci([100 * (A[s] - B[s]) for s in range(10, 20)])
    print(f'- loop {100 * np.mean(list(A.values())):.2f}, plain-same {100 * np.mean(list(B.values())):.2f}: {fmt(ci)} '
          f'{mark(ci)}; diverged {sum(r["diverged"] for r in q)}')
    # E6 planted loop divergence rate
    q = [r for r in ex if r['label'] == 'E6_planted_loop_divrate']
    print(f'\n## E6 planted mlp64 loop mlp_12_T4 at 0.03/4000, seeds 20-39: diverged {sum(r["diverged"] for r in q)}/{len(q)} '
          f'(steps {[r["diverged_step"] for r in q if r["diverged"]]}); val % of the others: '
          f'{100 * np.mean([r["val"] for r in q if not r["diverged"]]):.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
