"""Reviewer E7c round 1: analysis of conf_budget.jsonl (and conf_extra.jsonl if present) against the builder's
finals. Paired differences over final seeds 0-9 with common.paired_ci; marks as in SPEC_E7 section 0 (these are
exploratory checks, not pre-registered verdicts).

Usage: cd verify/E7c_r1 && ~/.venvs/orin/bin/python conf_analyze.py > conf_analyze_out.txt
"""
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402


def mark(c):
    if c['mean'] >= 0.5 and c['lo'] > 0:
        return 'WORKS'
    if c['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fci(c):
    return f"{c['mean']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['wins']}/{c['n']}"


def main(argc: int, *argv: str) -> int:
    rows = [json.loads(l) for l in open(os.path.join(HERE, 'conf_budget.jsonl'))]
    builder = []
    for f in ('e7c_final_primary_s0', 'e7c_final_primary_s1'):
        builder += C.read_jsonl(f)
    btune = []
    for f in ('e7c_tune_primary_s0', 'e7c_tune_primary_s1'):
        btune += C.read_jsonl(f)
    B = defaultdict(dict)
    for r in builder:
        B[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']

    # 1. bit-exact reproduction of the builder's tuning rows (pre-registered grid points)
    bt = {(r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed']): r['val'] for r in btune}
    tune = [r for r in rows if r['kind'] == 'tune']
    shared = [r for r in tune if (r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed']) in bt]
    eq = sum(1 for r in shared if bt[(r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed'])] == r['val'])
    print(f'builder tuning rows reproduced bit for bit (lora-u, lora-gboth, pre-registered grid points): {eq}/{len(shared)}')

    picks = {(r['task'], r['arm']): r for r in rows if r['kind'] == 'pick'}
    F = defaultdict(dict)  # (task, arm, which) -> seed -> test
    for r in rows:
        if r['kind'] != 'final':
            continue
        F[(r['task'], r['arm'], (r['lr'], r['steps']))][r['seed']] = r['test']
    print('\n## picks (mean tuning val)')
    for (t, a), p in sorted(picks.items()):
        print(f"{t} {a}: pre-registered grid {tuple(p['pre'][0])} {p['pre'][1]:.4f}; extended grid {tuple(p['ext'][0])} "
              f"{p['ext'][1]:.4f}; stored {[r['stored'] for r in rows if r['kind'] == 'final' and r['task'] == t and r['arm'] == a][0]}")

    def test(t, a, which):
        p = picks[(t, a)][which][0]
        return F[(t, a, tuple(p))]

    print('\n## builder finals reproduced (lora-u, lora-gboth, pre-registered pick)')
    for t, a in itertools.product(['planted', 'global'], ['lora-u', 'lora-gboth']):
        mine = test(t, a, 'pre')
        same = sum(mine[s] == B[(t, 0.1, a)][s] for s in range(10))
        print(f'{t} {a}: {same}/10 identical test')

    print('\n## mean test (final seeds 0-9)')
    for t in ['planted', 'global']:
        for a in ['lora-u', 'lora-ufill', 'lora-ufill3', 'lora-gboth']:
            print(f"{t} {a}: pre {np.mean(list(test(t, a, 'pre').values())):.3f}  ext {np.mean(list(test(t, a, 'ext').values())):.3f}")
        print(f"{t} lora-galloc (builder): {np.mean(list(B[(t, 0.1, 'lora-galloc')].values())):.3f}")

    print('\n## paired differences (points), pre-registered grid picks unless stated')
    for t in ['planted', 'global']:
        galloc = B[(t, 0.1, 'lora-galloc')]
        ginit = B[(t, 0.1, 'lora-ginit')]
        for which in ('pre', 'ext'):
            arms = {a: test(t, a, which) for a in ['lora-u', 'lora-ufill', 'lora-ufill3', 'lora-gboth']}
            pairs = [('lora-gboth', 'lora-u'), ('lora-gboth', 'lora-ufill'), ('lora-gboth', 'lora-ufill3'),
                     ('lora-ufill', 'lora-u'), ('lora-ufill3', 'lora-u')]
            for a1, a2 in pairs:
                c = C.paired_ci([100 * (arms[a1][s] - arms[a2][s]) for s in range(10)])
                print(f'{t} [{which}] {a1} - {a2}: {fci(c)} {mark(c)}')
            if which == 'pre':
                for nm, ref in (('lora-galloc (builder)', galloc), ('lora-ginit (builder)', ginit)):
                    for a2 in ['lora-ufill', 'lora-ufill3']:
                        c = C.paired_ci([100 * (ref[s] - arms[a2][s]) for s in range(10)])
                        print(f'{t} [pre] {nm} - {a2}: {fci(c)} {mark(c)}')

    ex = os.path.join(HERE, 'conf_extra.jsonl')
    if os.path.exists(ex):
        print('\n## conf_extra')
        er = [json.loads(l) for l in open(ex)]
        for kind in sorted(set(r['kind'] for r in er)):
            rr = [r for r in er if r['kind'] == kind]
            print(kind, len(rr), 'rows')
        sd = {r['seed']: r['test'] for r in er if r['kind'] == 'sd_loragrid'}
        if sd:
            ga = B[('digits10', 0.1, 'lora-galloc')]
            c = C.paired_ci([100 * (ga[s] - sd[s]) for s in range(10)])
            print(f"small-dense digits10 b0.1 at the LoRA-grid pick (lr 0.03, 4000): mean test {np.mean(list(sd.values())):.3f}; "
                  f"HC2 digits10 (lora-galloc - this small-dense): {fci(c)} {mark(c)}")
            gb = B[('digits10', 0.1, 'lora-gboth')]
            c = C.paired_ci([100 * (gb[s] - sd[s]) for s in range(10)])
            print(f'  lora-gboth - this small-dense: {fci(c)} {mark(c)}')
        fr = defaultdict(dict)
        for r in er:
            if r['kind'] == 'fresh_hc1':
                fr[(r['task'], r['arm'])][r['seed']] = r['test']
        if fr:
            print('fresh seeds 10-19, beta 0.1 (exploratory):')
            for t in ['digits10', 'planted', 'global']:
                u, g = fr[(t, 'lora-u')], fr[(t, 'lora-gboth')]
                ss = sorted(set(u) & set(g))
                c = C.paired_ci([100 * (g[s] - u[s]) for s in ss])
                print(f'  {t}: lora-u {np.mean([u[s] for s in ss]):.3f} lora-gboth {np.mean([g[s] for s in ss]):.3f} '
                      f'HC1 (gboth - u) {fci(c)} {mark(c)}')
                if (t, 'lora-ufill') in fr:
                    f_ = fr[(t, 'lora-ufill')]
                    c = C.paired_ci([100 * (g[s] - f_[s]) for s in ss])
                    print(f'     lora-ufill {np.mean([f_[s] for s in ss]):.3f}; gboth - ufill {fci(c)} {mark(c)}')
                    c = C.paired_ci([100 * (f_[s] - u[s]) for s in ss])
                    print(f'     ufill - u {fci(c)} {mark(c)}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
