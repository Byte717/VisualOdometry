"""Reviewer round 2 (E5): recompute every paired CI and verdict in RESULT_E5.md from the JSONL.

Reads results/e5_training.jsonl (code f68c8411cf2bff3e) and results/e5_explore.jsonl (code d1ca2001f2abea78).
Uses common.paired_ci (the SPEC's tool) and, as a cross-check, an independent bootstrap with another RNG seed.
Marks are re-implemented here from SPEC section 0 and the E5c compute mark, not imported from the builder.
No training, no test reads beyond the recorded rows.

Usage: recheck_cis.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code'))
import common as C  # noqa: E402

MAIN = 'f68c8411cf2bff3e'
EXPL = 'd1ca2001f2abea78'


def gain(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def compute_mark(saving, ci):
    if saving >= 0.20 and ci['lo'] > -0.3:
        return 'WORKS'
    if saving < 0.20 or ci['hi'] < -0.3:
        return 'FAILS'
    return 'UNCLEAR'


def table(name, code):
    T = {}
    for r in C.read_jsonl(name):
        if r.get('kind') == 'final' and r.get('code') == code:
            T.setdefault(r['task'], {}).setdefault(r['arm'], {})[r['seed']] = r
    return T


def ci(a, b, seeds):
    d = [100 * (a[s]['test_acc'] - b[s]['test_acc']) for s in seeds]
    c = C.paired_ci(d)
    c2 = C.paired_ci(d, seed=12345)
    c['lo2'], c['hi2'] = c2['lo'], c2['hi']
    return c


def fmt(c):
    return (f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['wins']}/{c['losses']} "
            f"(alt-RNG [{c['lo2']:+.2f}, {c['hi2']:+.2f}])")


def main(argc: int, *argv: str) -> int:
    M = table('e5_training', MAIN)
    X = table('e5_explore', EXPL)
    S = list(range(10))
    for task in ('digits10', 'planted'):
        m, x = M[task], X[task]
        print(f'\n######## {task}')
        print('raw test means:', {a: round(100 * np.mean([m[a][s]['test_acc'] for s in S]), 2) for a in m})
        print('raw val means :', {a: round(100 * np.mean([m[a][s]['val_acc'] for s in S]), 2) for a in m})
        print('LRs:', {a: m[a][0]['lr'] for a in m})
        print('\nvs B0 / B1 / control (seeds 0-9):')
        ctrl = {'gate': 'randgate', 'scale': 'randgate', 'realloc': 'realloc_rand', 'freeze': 'freeze_fixed'}
        for arm in m:
            if arm == 'plain_tmg':
                continue
            cells = []
            for ref in ('plain_tmg', 'plain_full', ctrl.get(arm)):
                if ref is None or ref == arm:
                    continue
                c = ci(m[arm], m[ref], S)
                cells.append(f'vs {ref}: {fmt(c)} {gain(c)}')
            print(f'  {arm:16s} ' + ' | '.join(cells))
        print('\npairs:')
        for a, b in (('realloc', 'realloc_inv'), ('realloc_inv', 'realloc_rand'), ('freeze', 'freeze_td'),
                     ('freeze_td', 'freeze_fixed'), ('realloc_path', 'realloc_inv_path'),
                     ('realloc_inv_path', 'realloc_rand'), ('freeze_path', 'freeze_td'), ('freeze_path', 'plain_tmg'),
                     ('realloc_path', 'plain_tmg'), ('freeze_td', 'plain_tmg')):
            c = ci(m[a], m[b], S)
            print(f'  {a} - {b}: {fmt(c)} {gain(c)}')
        print('\nE5c compute marks (gross / net weight-grad / total-net) vs plain_tmg:')
        for arm in ('freeze', 'freeze_fixed', 'freeze_td', 'freeze_path'):
            rs = [m[arm][s] for s in S]
            c = ci(m[arm], m['plain_tmg'], S)
            g = np.mean([r['saving'] for r in rs])
            n = np.mean([r['saving'] - r['guide_cost_rel'] for r in rs])
            tn = np.mean([r['saving_total'] - r['guide_total_rel'] for r in rs])
            print(f'  {arm:13s} gross {g:.3f} net {n:.3f} total-net {tn:.3f}; {fmt(c)} -> '
                  f'{compute_mark(g, c)} / {compute_mark(n, c)} / {compute_mark(tn, c)}')
        # exploratory file
        print('\nexplore part A (seeds 10-29, and pooled 0-29):')
        SA = list(range(10, 30))
        for arm in ('plain_full', 'gate', 'scale', 'randgate'):
            c = ci(x[arm], x['plain_tmg'], SA)
            pa = {**m[arm], **{s: x[arm][s] for s in SA}}
            pb = {**m['plain_tmg'], **{s: x['plain_tmg'][s] for s in SA}}
            cp = ci(pa, pb, list(range(30)))
            extra = ''
            if arm in ('gate', 'scale'):
                extra = f" | vs randgate {fmt(ci(x[arm], x['randgate'], SA))}"
            print(f'  {arm:10s} 10-29 {fmt(c)} {gain(c)} | pooled {fmt(cp)} {gain(cp)}{extra}')
        same = sum(x['plain_tmg'][s]['test_acc'] == m['plain_tmg'][s]['test_acc'] for s in S)
        print(f'  determinism plain_tmg seeds 0-9 explore vs main: {same}/10 identical')
        print('\nexplore parts B, C (seeds 0-9):')
        for arm in ('stop_equal', 'freeze0', 'prune_low', 'prune_high', 'prune_rand', 'small_fixed'):
            c = ci(x[arm], m['plain_tmg'], S)
            line = f'  {arm:11s} LR {x[arm][0]["lr"]} params {np.mean([x[arm][s]["params"] for s in S]):.0f} vs B0 {fmt(c)} {gain(c)}'
            if arm.startswith('prune'):
                c2 = ci(x[arm], x['small_fixed'], S)
                line += f' | vs small_fixed {fmt(c2)} {gain(c2)}'
            print(line)
        for a, b, sa, sb in (('freeze', 'stop_equal', m, x), ('freeze_td', 'stop_equal', m, x),
                             ('freeze0', 'freeze', x, m), ('prune_low', 'prune_high', x, x), ('prune_low', 'prune_rand', x, x)):
            c = ci(sa[a], sb[b], S)
            print(f'  {a} - {b}: {fmt(c)} {gain(c)}')
        rs = [x['stop_equal'][s] for s in S]
        print(f'  stop_equal steps {rs[0]["steps"]} steps_run {np.mean([r["steps_run"] for r in rs])}')
        rs = [x['freeze0'][s] for s in S]
        print(f'  freeze0 steps_run {np.mean([r["steps_run"] for r in rs])} total-net '
              f'{np.mean([r["saving_total"] - r["guide_total_rel"] for r in rs]):.3f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
