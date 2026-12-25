"""T4cd helpers (SPEC_T4.md sections T4c and T4d). Library module for the t4cd_* scripts.

- count(acc, n): exact number of correct answers from a stored accuracy (acc x n rounded).
- pick_recipe(totals): the recipe rule of T4c, also used for every T4d arm:
  highest total correct val answers over the tuning seeds (equal set sizes, so this is the mean-val rule
  without float ties); ties go to fewer steps, then the smaller lr, then SGD before Adam.
- mark(ci): the SPEC section 0 marks for a paired difference in accuracy points.
- drop_mark(ci): descriptive only (decided before any T4c run): the HURTS criterion of SPEC section 0
  applied to a difference d whose negative is a drop (mean drop >= 0.5 and CI of the drop excludes 0).
"""
import os

import numpy as np

import tcommon as T
from tcommon import C
import t3_pointer as TP

HERE = os.path.dirname(os.path.abspath(__file__))
OPT_GRID, STEPS_GRID, TUNE, FINAL = TP.OPT_GRID, TP.STEPS_GRID, TP.TUNE, TP.FINAL
VARIANTS = ('rep', 'add', 'lin', 'mlp')


def count(acc, n):
    return int(round(float(acc) * n))


def recipe_key(o, lr, st):
    """Sort key for ties (smaller is preferred): fewer steps, smaller lr, SGD before Adam."""
    return (st, lr, 0 if o == 'sgd' else 1)


def pick_recipe(totals):
    """totals: {(opt, lr, steps): total correct val answers over the tuning seeds}. Returns (opt, lr, steps,
    total, table) with table sorted best first."""
    table = sorted(totals.items(), key=lambda kv: (-kv[1], recipe_key(*kv[0])))
    (o, lr, st), tot = table[0]
    return o, lr, st, tot, table


def totals_from_rows(rows, n_per_seed, val_field='val_count'):
    """Group rows by recipe; require every tuning seed; sum the exact val counts."""
    by = {}
    for r in rows:
        by.setdefault((r['opt'], r['lr'], r['steps']), {})[r['seed']] = r[val_field]
    out = {}
    for o, lr in OPT_GRID:
        for st in STEPS_GRID:
            d = by.get((o, lr, st), {})
            if sorted(d) != sorted(TUNE):
                raise RuntimeError(f'stage 2 incomplete: {o} {lr} {st} seeds {sorted(d)}')
            out[(o, lr, st)] = int(sum(d.values()))
    return out


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def drop_mark(ci):
    """ci of d = (new - reference); a drop is -d. 'falls' if mean drop >= 0.5 and the drop's CI lower > 0."""
    return 'falls' if (-ci['mean'] >= 0.5 and -ci['hi'] > 0) else 'no clear fall'


def paired(a, b):
    """a, b: {seed: accuracy in [0, 1]}; per-seed difference in points, paired over the common seeds."""
    seeds = sorted(set(a) & set(b))
    d = [100.0 * (a[s] - b[s]) for s in seeds]
    ci = C.paired_ci(d)
    return ci, d, seeds


def fmt(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def read(name):
    p = os.path.join(T.RESULTS, f'{name}.jsonl')
    return T.read_jsonl(name) if os.path.exists(p) else []
