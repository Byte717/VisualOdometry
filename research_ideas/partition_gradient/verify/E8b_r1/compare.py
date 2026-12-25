"""Review round 1 of E8b: compare my rerun records (rerun_{tune,final}.jsonl) with the builder's records.

Per net: dense val/test; the error tables (bit for bit, and max relative difference); my own refit-violation
count and cells; the Kronecker least-squares check of the refit. Per arm row (task, seed, mode, beta, arm):
ranks, bits, bytes, predicted E, val, test. Then the picks re-made from my tune rows and the primary differences
(HE6, HE7, HE8) recomputed from my final rows, against the builder's numbers.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E8b_r1/compare.py
Output: verify/E8b_r1/compare_out.txt (also printed).
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

OUT = []
BITS = ['2', '3', '4', '8']
ARMS = ['q2', 'q3', 'q4', 'q8', 'q2-refit', 'q3-refit', 'q4-refit', 'q8-refit', 'qmix', 'qmix-refit']
TASKS = ['digits10', 'planted', 'global']
FINAL = list(range(10))


def say(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


def rd(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS, HURTS' if (ci['mean'] <= -0.5 and ci['hi'] < 0) else 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def main(argc: int, *argv: str) -> int:
    mine = rd(os.path.join(HERE, 'rerun_tune.jsonl')) + rd(os.path.join(HERE, 'rerun_final.jsonl'))
    theirs = C.read_jsonl('e8b_tune') + C.read_jsonl('e8b_final')
    ttabs = C.read_jsonl('e8b_tables_tune') + C.read_jsonl('e8b_tables_final')
    say('# E8b review round 1: my rerun vs the builder\'s records\n')
    say(f"- my rows: {dict(Counter(r['kind'] for r in mine))}; code {sorted(set(r['code'] for r in mine))}")

    # dense nets
    tf = {(r['phase'], r['task'], r['seed']): r for r in theirs if r['kind'] == 'full'}
    mf = [r for r in mine if r['kind'] == 'full']
    eqv = sum(r['val'] == tf[(r['phase'], r['task'], r['seed'])]['val'] for r in mf)
    eqt = sum(r['test'] == tf[(r['phase'], r['task'], r['seed'])].get('test') for r in mf)
    say(f"- dense nets: {len(mf)}; val equal {eqv}/{len(mf)}; test equal {eqt}/{len(mf)} (tune rows have test None on both "
        f"sides); my K-FAC square roots equal e6c_kfac.sqrt_pair in {sum(r['sqrt_equal'] for r in mf)}/{len(mf)}")

    # tables
    tt = {(r['phase'], r['task'], r['seed']): r for r in ttabs}
    nent, neq, maxrel, spec_eq = 0, 0, 0.0, 0
    for r in mine:
        if r['kind'] != 'tables':
            continue
        o = tt[(r['phase'], r['task'], r['seed'])]
        spec_eq += r['spectra'] == o['spectra']
        for kind in ('plain', 'refit'):
            for lm, lo in zip(r[kind], o[kind]):
                for b in BITS:
                    a, c = np.array(lm[b]), np.array(lo[b])
                    nent += len(a)
                    neq += int((a == c).sum())
                    maxrel = max(maxrel, float(np.max(np.abs(a - c) / np.maximum(np.abs(c), 1e-300))))
    ntab = sum(r['kind'] == 'tables' for r in mine)
    say(f'- error tables: {ntab} nets; spectra identical {spec_eq}/{ntab}; table entries bit-identical {neq}/{nent}; '
        f'max relative difference {maxrel:.1e}')

    # refit monotonicity (my own count) and Kronecker check
    tm = {(r['phase'], r['task'], r['seed']): r for r in theirs if r['kind'] == 'check_refit_mono'}
    mm = [r for r in mine if r['kind'] == 'refit_mono']
    same = sum(r['violations'] == tm[(r['phase'], r['task'], r['seed'])]['violations'] and
               r['n_pairs'] == tm[(r['phase'], r['task'], r['seed'])]['n_pairs'] for r in mm)
    cells = [c for r in mm for c in r['cells']]
    say(f"- refit worse than the original V before quantising V (my count): {sum(r['violations'] for r in mm)} of "
        f"{sum(r['n_pairs'] for r in mm)} cells; equal to the builder's per-net count in {same}/{len(mm)} nets; "
        f"layers {dict(Counter(c[0] for c in cells))}, r {dict(Counter(c[1] for c in cells))}; "
        f"max original/E0 {max([c[3] for c in cells] or [0]):.1e}, max refit/E0 {max([c[4] for c in cells] or [0]):.1e}")
    kc = [r for r in mine if r['kind'] == 'kron_check']
    for key in sorted({(r['layer'] if r['layer'] < 5 else 'out', r['r'], r['b']) for r in kc}, key=str):
        rr = [r for r in kc if (r['layer'] if r['layer'] < 5 else 'out', r['r'], r['b']) == key]
        say(f"- refit vs Kronecker least squares with A kept, (layer, r, b) = {key}: {len(rr)} nets, V max rel diff "
            f"{max(r['V_max_rel_diff'] for r in rr):.1e}, objective: refit <= lstsq x (1 + 1e-9) in "
            f"{sum(r['obj_refit'] <= r['obj_kron'] * (1 + 1e-9) for r in rr)}/{len(rr)}, max rel diff "
            f"{max(r['obj_rel_diff'] for r in rr):.1e}")

    # arm rows
    ta = {(r['phase'], r['task'], r['seed'], r['mode'], r['beta'], r['arm']): r for r in theirs if r['kind'] == 'arm'}
    ma = [r for r in mine if r['kind'] == 'arm']
    f = Counter()
    diffs = []
    for r in ma:
        o = ta[(r['phase'], r['task'], r['seed'], r['mode'], r['beta'], r['arm'])]
        f['rows'] += 1
        f['ranks'] += r['ranks'] == o['ranks']
        f['bits'] += r['bits'] == o['bits']
        f['bytes'] += r['bytes'] == o['bytes'] and r['factor_bytes'] == o['factor_bytes'] and r['budget'] == o['budget']
        f['pred_E'] += r['pred_E'] == o['pred_E']
        f['pred_E_1e-12'] += abs(r['pred_E'] - o['pred_E']) <= 1e-12 * o['pred_E']
        f['built_E_1e-9'] += abs(r['built_E'] - o['pred_E']) <= 1e-9 * o['pred_E']
        f['val'] += r['val'] == o['val']
        f['test'] += r['test'] == o['test']
        f['budget_ok'] += r['budget_ok']
        allsame = (r['ranks'] == o['ranks'] and r['bits'] == o['bits'] and r['val'] == o['val'] and r['test'] == o['test']
                   and r['bytes'] == o['bytes'])
        f['all'] += allsame
        if not allsame:
            diffs.append((r['phase'], r['task'], r['seed'], r['mode'], r['beta_name'], r['arm'], r['ranks'], o['ranks'],
                          r['val'], o['val'], r['test'], o['test']))
    say(f"- arm rows compared: {f['rows']}; equal: ranks {f['ranks']}, bits {f['bits']}, bytes/budget {f['bytes']}, "
        f"predicted E bit-identical {f['pred_E']} (within 1e-12: {f['pred_E_1e-12']}), weights rebuilt reproduce the "
        f"predicted E (1e-9) {f['built_E_1e-9']}, val {f['val']}, test {f['test']}; within budget {f['budget_ok']}; "
        f"rows equal in every field {f['all']}")
    for d in diffs[:20]:
        say(f'  DIFF {d}')
    by = Counter((r['phase'], r['task']) for r in ma)
    say(f'- arm rows per (phase, task): {dict(by)}')

    # picks from my tune rows
    mt = defaultdict(dict)
    for r in ma:
        if r['phase'] == 'tune':
            mt[(r['task'], r['mode'], r['beta'], r['arm'])][r['seed']] = r['val']
    picks = {(p['task'], p['mode'], p['beta']): p for p in theirs if p['kind'] == 'pick'}
    if len(mt) == 3 * 2 * 3 * 10 and all(len(v) == 3 for v in mt.values()):
        nm = 0
        for (task, mode, beta), p in picks.items():
            means = {a: float(np.mean([mt[(task, mode, beta, a)][s] for s in (100, 101, 102)])) for a in ARMS}
            for key, cands in [('best_fixed', ARMS[:4]), ('best_fixed_refit', ARMS[4:8]), ('he8_best', ARMS)]:
                best = None
                for a in cands:
                    if best is None or means[a] > means[best]:
                        best = a
                nm += best != p[key]
        say(f'- picks re-made from my tune rows (float means, earlier arm on exact ties): differ from the recorded picks '
            f'in {nm} of {3 * len(picks)}')

    # primary differences from my final rows
    mfn = defaultdict(dict)
    for r in ma:
        if r['phase'] == 'final':
            mfn[(r['task'], r['mode'], r['beta'], r['arm'])][r['seed']] = r['test']
    small = C.read_jsonl('e7b_small')
    SD = defaultdict(dict)
    for r in small:
        if r['kind'] == 'final':
            SD[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']
    if all(len(mfn[(t, 'weights', 0.05, a)]) == 10 for t in TASKS for a in ARMS):
        say('\nPrimary differences from my final rows (recorded picks):')
        for t in TASKS:
            p = picks[(t, 'weights', 0.05)]['best_fixed_refit']
            ci = C.paired_ci([100 * (mfn[(t, 'weights', 0.05, 'qmix-refit')][s] - mfn[(t, 'weights', 0.05, p)][s])
                              for s in FINAL])
            say(f'- HE6 {t}: qmix-refit - {p} = {fmt(ci)} {mark(ci)}')
        for b in (3, 2):
            for t in TASKS:
                ci = C.paired_ci([100 * (mfn[(t, 'weights', 0.05, f'q{b}-refit')][s] - mfn[(t, 'weights', 0.05, f'q{b}')][s])
                                  for s in FINAL])
                say(f'- HE7 {t}: q{b}-refit - q{b} = {fmt(ci)} {mark(ci)}')
        for beta in (0.05, 1 / 32):
            for t in TASKS:
                p = picks[(t, 'weights', beta)]['he8_best']
                if len(mfn[(t, 'weights', beta, p)]) != 10:
                    continue
                ci = C.paired_ci([100 * (mfn[(t, 'weights', beta, p)][s] - SD[(t, beta, 'small-dense')][s]) for s in FINAL])
                say(f'- HE8 {t} beta {beta:.4g}: {p} - small-dense = {fmt(ci)} {mark(ci)}')
    say('\nEXIT 0')
    with open(os.path.join(HERE, 'compare_out.txt'), 'w') as fo:
        fo.write('\n'.join(OUT) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
