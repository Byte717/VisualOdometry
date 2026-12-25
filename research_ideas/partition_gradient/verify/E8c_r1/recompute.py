"""Reviewer E8c round 1: recompute every number of RESULT_E8c.md from the builder's JSONL records.

Independent of code/e8c_analyze.py (not imported). Uses common.paired_ci (one list of per-seed differences) and
its own mark rule (SPEC_E8c section 3): REAL mean >= 0.5 and CI lower > 0; ARTIFACT CI upper < 0.2; else UNCLEAR.

Each expected value is copied from RESULT_E8c.md with the number of decimals printed there; a value is a mismatch
if |got - expected| > 0.5 unit of the last printed decimal (+ 1e-12).

Run from verify/E8c_r1/: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

TASKS = ['digits10', 'planted', 'global']
DECAYS = ['wd0', 'wd0.001', 'wd0.01', 'wd0.03']
HID = (1, 2, 3, 4)
SEEDS = list(range(10))
MISM = []
NCHK = [0]


def rd(name):
    with open(os.path.join(ROOT, 'results', name + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


def chk(label, got, exp, dec):
    NCHK[0] += 1
    if got is None or exp is None:
        ok = got is None and exp is None
    elif isinstance(exp, str):
        ok = got == exp
    else:
        ok = abs(got - exp) <= 0.5 * 10 ** (-dec) + 1e-12
    if not ok:
        MISM.append((label, got, exp))
        print(f'  MISMATCH {label}: got {got} expected {exp}')
    return ok


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'REAL'
    if ci['hi'] < 0.2:
        return 'ARTIFACT'
    return 'UNCLEAR'


def chk_ci(label, ci, mean, lo, hi, wins, n, mk=None, dec=3):
    chk(label + ' mean', ci['mean'], mean, dec)
    if lo is not None:
        chk(label + ' lo', ci['lo'], lo, dec)
        chk(label + ' hi', ci['hi'], hi, dec)
    if wins is not None:
        chk(label + ' wins', ci['wins'], wins, 0)
        chk(label + ' n', ci['n'], n, 0)
    if mk is not None:
        chk(label + ' mark', mark(ci), mk, 0)


def load():
    nets, cs = {}, {}
    nrows = 0
    for name in ('e8c_nets_a', 'e8c_nets_b'):
        for r in rd(name):
            nrows += 1
            if r['kind'] == 'net':
                nets[(r['task'], r['decay_id'], r['seed'])] = r
            else:
                cs[(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'],
                    r['window'])] = r
    return nets, cs, nrows


def per_net(cs, t, d, s, met, dl, w, layers=HID):
    a, b = [], []
    for l in layers:
        r0 = cs[(t, d, s, l, met, 'W0', dl, w)]
        r1 = cs[(t, d, s, l, met, 'W0null', dl, w)]
        if r0['value'] is None or r1['value'] is None:
            return None
        a.append(r0['value'])
        b.append(r1['value'])
    return np.mean(a), np.mean(b)


def cell(nets, cs, t, d, met, dl, w, layers=HID, which='nc'):
    a, b, und = [], [], 0
    for s in SEEDS:
        n = nets[(t, d, s)]
        if which == 'nc' and n['collapsed']:
            continue
        if which == 'e8a' and n['test'] < {'digits10': 0.2, 'planted': 0.6, 'global': 0.6}[t]:
            continue
        v = per_net(cs, t, d, s, met, dl, w, layers)
        if v is None:
            und += 1
            continue
        a.append(v[0])
        b.append(v[1])
    if not a:
        return None, und, None, None
    a, b = np.array(a), np.array(b)
    return C.paired_ci(list(a - b)), und, float(a.mean()), float(b.mean())


def main(argc: int, *argv: str) -> int:
    nets, cs, nrows = load()
    print('rows', nrows, 'nets', len(nets), 'c rows', len(cs))
    chk('rows nets_a+b', nrows, 12560 + 6280, 0)
    codes = {r.get('code') for r in cs.values()} | {n.get('code') for n in nets.values()}
    print('codes', codes)
    und = [r for r in cs.values() if r['value'] is None]
    chk('undefined rows', len(und), 772, 0)
    print('undefined rows all with error field', all('error' in r for r in und),
          'all in collapsed nets', all(nets[(r['task'], r['decay_id'], r['seed'])]['collapsed'] for r in und))
    ud = defaultdict(int)
    for r in und:
        ud[(r['task'], r['decay_id'], r['metric'])] += 1
    print('undefined by cell', dict(ud))
    chk('undef global wd0.03 kfac', ud[('global', 'wd0.03', 'kfac')], 560, 0)
    chk('undef global wd0.03 ef', ud[('global', 'wd0.03', 'ef')], 60, 0)
    chk('undef global wd0.03 tf', ud[('global', 'wd0.03', 'tf')], 60, 0)
    chk('undef global wd0.03 tf_exact', ud[('global', 'wd0.03', 'tf_exact')], 60, 0)
    chk('undef planted wd0.03 kfac', ud[('planted', 'wd0.03', 'kfac')], 32, 0)
    print('planted wd0.03 undefined seeds', sorted({r['seed'] for r in und if r['task'] == 'planted'}))
    # value = num/den consistency
    bad = 0
    for r in cs.values():
        if r['value'] is not None and r['metric'] != 'kfac_e8apath':
            if abs(r['value'] - r['num'] / r['den']) > 1e-12 * max(1, abs(r['value'])):
                bad += 1
    print('value != num/den rows:', bad)
    # completeness: rows per net
    per = defaultdict(int)
    for k in cs:
        per[k[:3]] += 1
    print('c rows per net: set', set(per.values()))

    # ---------------------------------------------------------------- section 2 checks
    print('\n== Section 2: built-in checks')
    for f in ('e8a_found', 'eq_test', 'eq_val', 'eq_train_acc', 'eq_train_loss'):
        chk(f, sum(bool(n.get(f)) for n in nets.values()), 120, 0)
    # independently: compare against E8a records directly
    e8a = {}
    for name in ('e8a_sgd_a', 'e8a_sgd_b'):
        for r in rd(name):
            if r['kind'] == 'net' and 'error' not in r:
                e8a[(r['task'], r['decay_id'], r['seed'])] = r
    eqd = sum(all(e8a[k][f] == n[f] for f in ('test', 'val', 'train_acc', 'train_loss')) and e8a[k]['c'] == n['e8a_c']
              for k, n in nets.items())
    chk('nets equal to E8a records (read directly)', eqd, 120, 0)
    eqc = [r['eq_e8a'] for r in cs.values() if r['metric'] == 'kfac_e8apath' and r['reference'] == 'W0']
    chk('e8apath eq 720', sum(eqc), 720, 0)
    chk('e8apath n 720', len(eqc), 720, 0)
    # independent: value of kfac_e8apath == e8a c
    n_ind = sum(cs[(k[0], k[1], k[2], l, 'kfac_e8apath', 'W0', 0.01, 'traj30')]['value'] == e8a[k]['c'][l]
                for k in nets for l in range(6))
    print('kfac_e8apath value == E8a c (my read):', n_ind, '/ 720')
    for coll, exp_eq, exp_n, exp_und, exp_rel in ((False, 630, 630, 0, 5.7e-8), (True, 0, 46, 44, 87)):
        eq, n, u, rel = 0, 0, 0, []
        for k, net in nets.items():
            if net['collapsed'] != coll:
                continue
            for l in range(6):
                r = cs[(k[0], k[1], k[2], l, 'kfac', 'W0', 0.01, 'traj30')]
                c8 = e8a[k]['c'][l]
                if r['value'] is None:
                    u += 1
                    continue
                n += 1
                eq += float(np.float32(r['value'])) == c8
                if c8 != 0:
                    rel.append(abs(r['value'] - c8) / abs(c8))
        print(f'  collapsed={coll}: fp32-equal {eq}/{n}, undefined {u}, max rel {max(rel):.3g}')
        chk(f'fp32eq coll={coll}', eq, exp_eq, 0)
        chk(f'n coll={coll}', n, exp_n, 0)
        chk(f'undef coll={coll}', u, exp_und, 0)
        chk(f'maxrel coll={coll}', float(f'{max(rel):.2g}'), exp_rel, 9)
    # collapsed: small damping, |c_l| max, rel to plain
    coll_layers = [(k, l) for k, n in nets.items() if n['collapsed'] for l in range(6)]
    chk('collapsed layers', len(coll_layers), 90, 0)
    small = 0
    for k, l in coll_layers:
        r = cs[(k[0], k[1], k[2], l, 'kfac', 'W0', 0.01, 'traj30')]
        small += 0.01 * min(r['mean_diag_Sg'], r['mean_diag_Sh']) < 1e-10
    chk('collapsed layers with 0.01 mean diag < 1e-10', small, 90, 0)
    cmax = max(abs(e8a[k]['c'][l]) for k, l in coll_layers)
    chk('collapsed max |c_l|', float(f'{cmax:.2g}'), 4.8e-9, 12)
    relp = [abs(e8a[k]['c'][l] - cs[(k[0], k[1], k[2], l, 'plain', 'W0', None, None)]['value']) /
            max(abs(cs[(k[0], k[1], k[2], l, 'plain', 'W0', None, None)]['value']), 1e-300) for k, l in coll_layers]
    chk('collapsed median rel to plain (1.1%)', np.median(relp), 0.011, 3)
    nc = [cs[(k[0], k[1], k[2], l, 'kfac', 'W0', 0.01, 'traj30')] for k, n in nets.items() if not n['collapsed']
          for l in range(6)]
    chk('smallest 0.01 mean diag Sg nc', float(f"{0.01 * min(r['mean_diag_Sg'] for r in nc):.2g}"), 2.1e-12, 14)
    ab = []
    for k, n in nets.items():
        if n['collapsed']:
            continue
        for l in range(6):
            for ref in ('W0', 'W0null'):
                r1 = cs[(k[0], k[1], k[2], l, 'kfac', ref, 0.01, 'traj30')]['value']
                r2 = cs[(k[0], k[1], k[2], l, 'kfac_e8apath', ref, 0.01, 'traj30')]['value']
                ab.append(abs(r1 - r2) / abs(r2))
    chk('trace vs sqrt nc count', len(ab), 1260, 0)
    chk('trace vs sqrt nc max rel', float(f'{max(ab):.2g}'), 5.9e-8, 10)
    st = rd('e8c_selftest')
    chk('selftest rows', len(st), 18, 0)
    print('selftest all ok', all(r['ok'] for r in st))
    chk('selftest trace rel', float(f"{max(r['rel_diff'] for r in st if r['test'] == 'trace_vs_sqrt'):.2g}"), 3.4e-15, 17)
    chk('selftest grad rel', float(f"{max(r['worst_rel'] for r in st if r['test'] == 'per_example_grad'):.2g}"),
        2.1e-13, 15)
    chk('selftest exact vs draws', max(r['rel_den'] for r in st if r['test'] == 'tf_exact_vs_mc400'), 0.035, 3)

    # ---------------------------------------------------------------- section 3: HE12
    print('\n== HE12')
    exp = {'digits10': (1.049, 0.046, 1.003, 0.908, 1.101, 10, 10), 'planted': (1.213, -2.936, 4.149, 2.397, 6.063, 7, 7)}
    for t, e in exp.items():
        ci, u, a, b = cell(nets, cs, t, 'wd0.03', 'kfac', 0.01, 'traj30')
        print(f'  {t}: c(W0) {a:+.3f} c(W0\') {b:+.3f} d {ci["mean"]:+.3f} [{ci["lo"]:+.3f}, {ci["hi"]:+.3f}] '
              f'{ci["wins"]}/{ci["n"]} {mark(ci)}')
        chk(f'HE12 {t} cW0', a, e[0], 3)
        chk(f'HE12 {t} cW0n', b, e[1], 3)
        chk_ci(f'HE12 {t}', ci, e[2], e[3], e[4], e[5], e[6], 'REAL')
    ci, u, a, b = cell(nets, cs, 'planted', 'wd0.03', 'kfac', 0.01, 'traj30', which='all')
    chk_ci('HE12 planted all', ci, 3.631, 1.876, 5.548, 8, 8, 'REAL')
    chk('HE12 planted all undefined', u, 2, 0)
    v6 = per_net(cs, 'planted', 'wd0.03', 6, 'kfac', 0.01, 'traj30')
    print('  planted seed 6 d', v6[0] - v6[1])
    ci, u, a, b = cell(nets, cs, 'planted', 'wd0.03', 'kfac', 0.01, 'traj30', which='e8a')
    chk_ci('HE12 planted e8a rule', ci, 3.859, 2.028, 6.091, 6, 6, 'REAL')
    ci, u, a, b = cell(nets, cs, 'global', 'wd0.03', 'kfac', 0.01, 'traj30', which='all')
    print('  global all nets: ci', ci, 'undefined', u)

    # ---------------------------------------------------------------- HE13
    print('\n== HE13')
    he13 = {('digits10', 'traj30'): [(1.004, .907, 1.105, 10, 10), (1.004, .907, 1.105, 10, 10), (1.003, .908, 1.101, 10, 10), (.983, .902, 1.066, 10, 10)],
            ('digits10', 'final'): [(1.030, .927, 1.130, 10, 10), (1.030, .927, 1.130, 10, 10), (1.028, .927, 1.126, 10, 10), (1.005, .920, 1.089, 10, 10)],
            ('planted', 'traj30'): [(4.664, 2.296, 7.181, 7, 7), (4.594, 2.293, 7.027, 7, 7), (4.149, 2.397, 6.063, 7, 7), (2.995, 2.238, 3.808, 7, 7)],
            ('planted', 'final'): [(3.879, .469, 7.489, 6, 7), (3.957, .839, 7.361, 6, 7), (4.021, 1.792, 6.527, 7, 7), (3.054, 2.050, 4.072, 7, 7)]}
    cw = defaultdict(list)
    for (t, w), lst in he13.items():
        for dl, e in zip((0.0, 1e-3, 1e-2, 1e-1), lst):
            ci, u, a, b = cell(nets, cs, t, 'wd0.03', 'kfac', dl, w)
            cw[t].append(a)
            chk_ci(f'HE13 {t} {w} {dl}', ci, *e, 'REAL')
    chk('HE13 digits10 cW0 min', min(cw['digits10']), 1.016, 3)
    chk('HE13 digits10 cW0 max', max(cw['digits10']), 1.080, 3)
    chk('HE13 planted cW0 min', min(cw['planted']), 1.188, 3)
    chk('HE13 planted cW0 max', max(cw['planted']), 1.216, 3)

    # ---------------------------------------------------------------- HE14
    print('\n== HE14')
    he14 = {('digits10', 'tf'): (1.086, .030, 1.056, .944, 1.171, 10, 10),
            ('digits10', 'ef'): (.958, .011, .947, .841, 1.056, 10, 10),
            ('planted', 'tf'): (1.221, -3.052, 4.273, 1.396, 7.561, 6, 7),
            ('planted', 'ef'): (1.206, -2.983, 4.189, 1.221, 7.542, 6, 7)}
    for (t, met), e in he14.items():
        ci, u, a, b = cell(nets, cs, t, 'wd0.03', met, None, 'final')
        chk(f'HE14 {t} {met} cW0', a, e[0], 3)
        chk(f'HE14 {t} {met} cW0n', b, e[1], 3)
        chk_ci(f'HE14 {t} {met}', ci, *e[2:], 'REAL')
    ci, u, a, b = cell(nets, cs, 'planted', 'wd0.03', 'tf', None, 'final', which='all')
    chk_ci('HE14 planted tf all', ci, 2.991, .775, 5.723, 8, 10)
    ci, u, a, b = cell(nets, cs, 'planted', 'wd0.03', 'ef', None, 'final', which='all')
    chk_ci('HE14 planted ef all', ci, 2.932, .690, 5.666, 8, 10)
    for t, e in (('digits10', (1.054, .932, 1.174)), ('planted', (4.298, 1.461, 7.585))):
        ci, u, a, b = cell(nets, cs, t, 'wd0.03', 'tf_exact', None, 'final')
        chk_ci(f'TFx {t}', ci, *e, None, None)
        _, _, a2, _ = cell(nets, cs, t, 'wd0.03', 'tf', None, 'final')
        print(f'  {t}: c_TF(W0) {a2:.3f} c_TFx(W0) {a:.3f} diff {abs(a2 - a):.3f}')
        chk(f'TF vs TFx within 0.03 {t}', abs(a2 - a) <= 0.03, True, 0)
    chk('4.5 c_TFx digits10 3e-2', cell(nets, cs, 'digits10', 'wd0.03', 'tf_exact', None, 'final')[2], 1.081, 3)
    chk('4.5 c_TFx planted 3e-2', cell(nets, cs, 'planted', 'wd0.03', 'tf_exact', None, 'final')[2], 1.222, 3)

    # ---------------------------------------------------------------- descriptive table
    print('\n== Descriptive table')
    desc = {
        ('digits10', 'wd0'): [(1.012, 1.014, 'REAL'), (1.308, 1.370, 'REAL'), (1.357, 1.449, 'REAL'), (1.357, 1.449, 'REAL')],
        ('digits10', 'wd0.001'): [(.369, .371, 'UNCLEAR'), (.951, 1.007, 'REAL'), (.955, .926, 'REAL'), (.940, .983, 'REAL')],
        ('digits10', 'wd0.01'): [(.067, .068, 'ARTIFACT'), (.975, 1.047, 'REAL'), (.981, 1.006, 'REAL'), (.936, 1.006, 'REAL')],
        ('digits10', 'wd0.03'): [(.048, .048, 'ARTIFACT'), (1.049, 1.003, 'REAL'), (1.086, 1.056, 'REAL'), (.958, .947, 'REAL')],
        ('planted', 'wd0'): [(1.000, .998, 'REAL'), (1.407, 1.304, 'REAL'), (.804, .804, 'REAL'), (.803, .731, 'REAL')],
        ('planted', 'wd0.001'): [(.327, .325, 'UNCLEAR'), (1.102, .926, 'REAL'), (1.038, .765, 'REAL'), (1.049, .733, 'REAL')],
        ('planted', 'wd0.01'): [(.013, .013, 'ARTIFACT'), (1.081, 1.593, 'REAL'), (1.147, 1.512, 'REAL'), (1.126, 1.332, 'REAL')],
        ('planted', 'wd0.03'): [(.007, .007, 'ARTIFACT'), (1.213, 4.149, 'REAL'), (1.221, 4.273, 'REAL'), (1.206, 4.189, 'REAL')],
        ('global', 'wd0'): [(1.001, 1.000, 'REAL'), (2.038, 1.728, 'REAL'), (.384, .369, 'UNCLEAR'), (.434, .516, 'REAL')],
        ('global', 'wd0.001'): [(.171, .171, 'ARTIFACT'), (1.321, 1.674, 'REAL'), (.652, .943, 'REAL'), (.655, .950, 'REAL')],
        ('global', 'wd0.01'): [(.016, .016, 'ARTIFACT'), (1.023, 1.262, 'REAL'), (.914, 1.531, 'REAL'), (.892, 1.644, 'REAL')],
    }
    mets = [('plain', None, None), ('kfac', 0.01, 'traj30'), ('tf', None, 'final'), ('ef', None, 'final')]
    vals = {}
    for (t, d), lst in desc.items():
        for (met, dl, w), (ea, ed, em) in zip(mets, lst):
            ci, u, a, b = cell(nets, cs, t, d, met, dl, w)
            vals[(t, d, met)] = a
            chk(f'desc {t} {d} {met} cW0', a, ea, 3)
            chk(f'desc {t} {d} {met} d', ci['mean'], ed, 3)
            chk(f'desc {t} {d} {met} mark', mark(ci), em, 0)
            if (t, d) == ('global', 'wd0.01'):
                chk(f'desc global wd0.01 n {met}', ci['n'], 8, 0)
    # c_plain - a_T excess
    for t in TASKS:
        ex = []
        for d in DECAYS:
            if (t, d, 'plain') in vals:
                aT = nets[(t, d, 0)]['a_T']
                ex.append(round(vals[(t, d, 'plain')] - aT, 3))
        print(f'  c_plain - a_T {t}: {ex}')
    exd = [vals[('digits10', d, 'plain')] - nets[('digits10', d, 0)]['a_T'] for d in DECAYS]
    for x, e in zip(exd, (0.012, 0.068, 0.067, 0.048)):
        chk('excess digits10', x, e, 3)
    exo = [vals[(t, d, 'plain')] - nets[(t, d, 0)]['a_T'] for t in ('planted', 'global') for d in DECAYS
           if (t, d, 'plain') in vals]
    chk('excess elsewhere max', max(exo), 0.037, 3)
    strong = [vals[(t, d, m)] for t in TASKS for d in ('wd0.01', 'wd0.03') for m in ('kfac', 'tf', 'ef')
              if (t, d, m) in vals]
    chk('strong decay range min', min(strong), 0.89, 2)
    chk('strong decay range max', max(strong), 1.22, 2)
    mid = [vals[(t, 'wd0.001', m)] for t in TASKS for m in ('kfac', 'tf', 'ef')
           if not (t == 'global' and m in ('tf', 'ef'))]
    chk('1e-3 range min', min(mid), 0.94, 2)
    chk('1e-3 range max', max(mid), 1.32, 2)
    print('  global 1e-3 TF/EF', vals[('global', 'wd0.001', 'tf')], vals[('global', 'wd0.001', 'ef')])
    # TF == EF count
    for t in TASKS:
        for d in DECAYS:
            eqn = nn = 0
            for s in SEEDS:
                if nets[(t, d, s)]['collapsed']:
                    continue
                nn += 1
                eqn += all(abs(cs[(t, d, s, l, 'tf', ref, None, 'final')]['value'] -
                               cs[(t, d, s, l, 'ef', ref, None, 'final')]['value']) <=
                           1e-12 * abs(cs[(t, d, s, l, 'ef', ref, None, 'final')]['value'])
                           for l in range(6) for ref in ('W0', 'W0null'))
            print(f'  TF==EF (rel 1e-12) {t} {d}: {eqn}/{nn}')
            if (t, d) == ('digits10', 'wd0'):
                chk('TF==EF digits10 wd0', eqn, 10, 0)
            elif nn:
                chk(f'TF==EF {t} {d} zero', eqn, 0, 0)
    chk('c_TFx digits10 wd0', cell(nets, cs, 'digits10', 'wd0', 'tf_exact', None, 'final')[2], 1.286, 3)

    # ---------------------------------------------------------------- 4.1 first and output layers
    print('\n== 4.1')
    t41 = {('digits10', 0): [(.65, .00, .653, 'REAL'), (.52, -.02, .540, 'REAL'), (.37, -.02, .385, 'UNCLEAR'), (.05, .00, None, None)],
           ('digits10', 5): [(.91, -.13, 1.047, 'REAL'), (.97, -.11, 1.084, 'REAL'), (.85, -.02, .866, 'REAL'), (.22, -.02, None, None)],
           ('planted', 0): [(.18, -.01, .192, 'UNCLEAR'), (.02, -.02, .039, 'ARTIFACT'), (.00, -.01, .016, 'ARTIFACT'), (.02, -.00, None, None)],
           ('planted', 5): [(2.32, 2.84, -.518, 'UNCLEAR'), (4.29, 7.32, -3.031, 'UNCLEAR'), (2.98, 5.69, -2.707, 'UNCLEAR'), (.16, .01, None, None)]}
    m41 = [('kfac', 0.01, 'traj30'), ('tf', None, 'final'), ('ef', None, 'final'), ('plain', None, None)]
    for (t, l), lst in t41.items():
        for (met, dl, w), (ea, eb, ed, em) in zip(m41, lst):
            ci, u, a, b = cell(nets, cs, t, 'wd0.03', met, dl, w, layers=(l,))
            chk(f'4.1 {t} l{l} {met} cW0', a, ea, 2)
            chk(f'4.1 {t} l{l} {met} cW0n', b, eb, 2)
            if ed is not None:
                chk(f'4.1 {t} l{l} {met} d', ci['mean'], ed, 3)
                chk(f'4.1 {t} l{l} {met} mark', mark(ci), em, 0)
    l0 = [cell(nets, cs, 'digits10', 'wd0.03', m, dl, w, layers=(0,))[2] for m, dl, w in m41[:3]]
    print('  digits10 l0 range', min(l0), max(l0))

    # ---------------------------------------------------------------- 4.2 per layer
    print('\n== 4.2')
    for t, e, em in (('digits10', (.999, 1.051, .999, 1.147), ('REAL',) * 4),
                     ('planted', (.972, 1.548, 1.314, 1.020), ('UNCLEAR', 'REAL', 'REAL', 'UNCLEAR'))):
        ds = []
        for l, ea, m_ in zip(HID, e, em):
            ci, u, a, b = cell(nets, cs, t, 'wd0.03', 'kfac', 0.01, 'traj30', layers=(l,))
            chk(f'4.2 {t} l{l} cW0', a, ea, 3)
            chk(f'4.2 {t} l{l} mark', mark(ci), m_, 0)
            ds.append(ci['mean'])
        if t == 'digits10':
            chk('4.2 digits10 d min', min(ds), 0.843, 3)
            chk('4.2 digits10 d max', max(ds), 1.274, 3)

    # ---------------------------------------------------------------- 4.3 single-null spread
    print('\n== 4.3 single-null spread')
    for t, e in (('planted', (6.86, -18.0, 13.4)), ('digits10', (0.19, None, None))):
        v = [cs[(t, 'wd0.03', s, l, 'kfac', 'W0null', 0.01, 'traj30')]['value'] for s in SEEDS for l in HID
             if not nets[(t, 'wd0.03', s)]['collapsed']]
        chk(f'4.3 {t} median |null|', float(np.median(np.abs(v))), e[0], 2)
        if e[1] is not None:
            chk(f'4.3 {t} null min', min(v), e[1], 1)
            chk(f'4.3 {t} null max', max(v), e[2], 1)

    # ---------------------------------------------------------------- 4.3 null family
    print('\n== 4.3 null family')
    rows = rd('e8c_nulls_a') + rd('e8c_nulls_b')
    nn_ = {(r['task'], r['decay_id'], r['seed']): r for r in rows if r['kind'] == 'net'}
    cn = {(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['delta'], r['window']): r
          for r in rows if r['kind'] == 'cnull'}
    chk('null nets', len(nn_), 120, 0)
    chk('null nets eq test', sum(r['eq_test_e8a'] for r in nn_.values()), 120, 0)
    chk('null rows', len(rows), 3920 + 1960, 0)
    chk('null collapse flags same', sum(nn_[k]['collapsed'] == nets[k]['collapsed'] for k in nn_), 120, 0)
    # null seeds distinct and not equal to net seeds or other nets' inits
    allseeds = [x for r in nn_.values() for x in r['null_seeds']]
    print('  null seeds: total', len(allseeds), 'distinct', len(set(allseeds)), 'min', min(allseeds),
          'overlap with seeds 0-9 or 100-102', len(set(allseeds) & set(range(10)) | set(allseeds) & {100, 101, 102}))
    # reproduce primary
    n_cmp, worst, ndiff = 0, 0.0, 0
    for (t, d, s, l, met, dl, w), r in cn.items():
        for ref, v in (('W0', r['value_W0']), ('W0null', r['null_values'][0])):
            p = cs.get((t, d, s, l, met, ref, dl, w))
            if p is None or p['value'] is None or v is None:
                continue
            n_cmp += 1
            ndiff += v != p['value']
            worst = max(worst, abs(v - p['value']))
    print(f'  null family vs primary: {n_cmp} values, {ndiff} not identical, max abs diff {worst}')
    chk('null-family comparisons', n_cmp, 10984, 0)
    chk('null-family max diff', worst, 0.0, 15)

    def arrs(t, d, met, dl, w):
        cw_, nl_ = [], []
        for s in SEEDS:
            if nets[(t, d, s)]['collapsed']:
                continue
            a, b = [], []
            ok = True
            for l in HID:
                r = cn[(t, d, s, l, met, dl, w)]
                if r['value_W0'] is None or any(x is None for x in r['null_values']):
                    ok = False
                    break
                a.append(r['value_W0'])
                b.append(r['null_values'])
            if ok:
                cw_.append(np.mean(a))
                nl_.append(np.mean(np.array(b), 0))
        return np.array(cw_), np.array(nl_)

    tab = {('digits10', 'wd0'): ((40, 0, 0), 1.308, .031, .101, 12.9, .000, (1.312, 1.292, 1.332, None, None)),
           ('digits10', 'wd0.001'): ((40, 0, 0), .951, .027, .108, 8.9, .000, (.955, .937, .973, None, None)),
           ('digits10', 'wd0.01'): ((40, 0, 0), .975, .050, .202, 4.9, .000, (.989, .957, 1.023, None, None)),
           ('digits10', 'wd0.03'): ((40, 0, 0), 1.049, .039, .230, 4.8, .000, (1.052, 1.018, 1.084, None, None)),
           ('planted', 'wd0'): ((40, 0, 0), 1.407, .039, .271, 5.1, .000, (1.403, 1.366, 1.439, None, None)),
           ('planted', 'wd0.001'): ((39, 1, 0), 1.102, .061, .674, 1.8, .052, (1.143, 1.100, 1.187, None, None)),
           ('planted', 'wd0.01'): ((17, 23, 0), 1.081, .167, 2.045, .6, .305, (.965, .746, 1.192, None, None)),
           ('planted', 'wd0.03'): ((7, 31, 2), 1.213, .239, 4.445, .3, .389, (1.090, .382, 1.705, 6, 7)),
           ('global', 'wd0'): ((40, 0, 0), 2.038, .058, .632, 3.1, .000, (1.996, 1.921, 2.058, None, None)),
           ('global', 'wd0.001'): ((38, 2, 0), 1.321, .063, 1.158, 1.1, .120, (1.350, 1.216, 1.497, None, None)),
           ('global', 'wd0.01'): ((17, 23, 0), 1.023, .080, 1.705, .6, .278, (1.073, .922, 1.217, 8, 8))}
    for (t, d), (mk, cmean, csd, sdn, z, ge, vm) in tab.items():
        cw_, nl_ = arrs(t, d, 'kfac', 0.01, 'traj30')
        marks = defaultdict(int)
        for k in range(nl_.shape[1]):
            marks[mark(C.paired_ci(list(cw_ - nl_[:, k])))] += 1
        chk(f'NF {t} {d} REAL', marks['REAL'], mk[0], 0)
        chk(f'NF {t} {d} UNCLEAR', marks['UNCLEAR'], mk[1], 0)
        chk(f'NF {t} {d} ARTIFACT', marks['ARTIFACT'], mk[2], 0)
        chk(f'NF {t} {d} cW0 mean', cw_.mean(), cmean, 3)
        chk(f'NF {t} {d} cW0 sd', cw_.std(ddof=1), csd, 3)
        sdk = nl_.std(1, ddof=1)
        chk(f'NF {t} {d} sd(null)', float(np.median(sdk)), sdn, 3)
        zz = (cw_ - nl_.mean(1)) / sdk
        chk(f'NF {t} {d} z', float(np.median(zz)), z, 1)
        chk(f'NF {t} {d} >=', float((nl_ >= cw_[:, None]).mean()), ge, 3)
        ci = C.paired_ci(list(cw_ - nl_.mean(1)))
        chk_ci(f'NF {t} {d} vs mean null', ci, vm[0], vm[1], vm[2], vm[3], vm[4], 'REAL')
        sd_null_k = nl_.std(0, ddof=1)
        chk(f'NF {t} {d} stability 0/40', int((sd_null_k <= cw_.std(ddof=1)).sum()), 0, 0)
        if (t, d) == ('planted', 'wd0.03'):
            chk('NF planted 3e-2 median null sd (between nets)', float(np.median(sd_null_k)), 3.78, 2)
    # HE13 per draw
    for t, e in (('digits10', 40), ('planted', 5)):
        cells = [(w, dl) for w in ('traj30', 'final') for dl in (1e-3, 1e-2, 1e-1)]
        A = {c: arrs(t, 'wd0.03', 'kfac', c[1], c[0]) for c in cells}
        n_all = sum(all(mark(C.paired_ci(list(A[c][0] - A[c][1][:, k]))) == 'REAL' for c in cells) for k in range(40))
        chk(f'NF HE13 {t}', n_all, e, 0)
    # HE14 per draw
    for t, met, e in (('digits10', 'tf', (40, 0, 0)), ('digits10', 'ef', (40, 0, 0)), ('planted', 'tf', (3, 36, 1)),
                      ('planted', 'ef', (4, 34, 2))):
        cw_, nl_ = arrs(t, 'wd0.03', met, None, 'final')
        marks = defaultdict(int)
        for k in range(nl_.shape[1]):
            marks[mark(C.paired_ci(list(cw_ - nl_[:, k])))] += 1
        chk(f'NF HE14 {t} {met} REAL', marks['REAL'], e[0], 0)
        chk(f'NF HE14 {t} {met} UNCLEAR', marks['UNCLEAR'], e[1], 0)
        chk(f'NF HE14 {t} {met} ARTIFACT', marks['ARTIFACT'], e[2], 0)
        if t == 'planted':
            ci = C.paired_ci(list(cw_ - nl_.mean(1)))
            e2 = {'tf': (6.718, .172, 15.442, 5, 7), 'ef': (6.935, .588, 15.388, 6, 7)}[met]
            chk_ci(f'NF HE14 planted {met} vs mean null', ci, *e2)
            print(f'  planted {met}: null layer-mean overall mean {nl_.mean():+.3f}, median within-net sd '
                  f'{np.median(nl_.std(1, ddof=1)):.2f}, max within-net sd {nl_.std(1, ddof=1).max():.2f}')
            if met == 'tf':
                chk('NF planted tf null mean -5.5', nl_.mean(), -5.5, 1)
    # metric-norm ratios (pre-registered null)
    print('\n== 4.4')
    e44 = {'digits10': (1.83, 2.85, 4.48, 4.15), 'planted': (2.28, 4.22, 9.88, 30.4), 'global': (3.60, 10.0, 30.6, None)}
    for t, e in e44.items():
        for d, ex in zip(DECAYS, e):
            rr = [cs[(t, d, s, l, 'kfac', 'W0', 0.01, 'traj30')]['den'] / cs[(t, d, s, l, 'kfac', 'W0null', 0.01, 'traj30')]['den']
                  for s in SEEDS for l in HID if not nets[(t, d, s)]['collapsed']]
            if ex is None:
                print('  global wd0.03 ratio cells', len(rr))
                continue
            dec = 1 if ex >= 10 else 2
            chk(f'4.4 {t} {d} median', float(np.median(rr)), ex, dec)
            if (t, d) == ('planted', 'wd0.03'):
                chk('4.4 planted 3e-2 min', min(rr), 1.35, 2)
                chk('4.4 planted 3e-2 max', max(rr), 494, 0)
    rr = []
    for s in SEEDS:
        if nets[('planted', 'wd0.03', s)]['collapsed']:
            continue
        for l in HID:
            r = cn[('planted', 'wd0.03', s, l, 'kfac', 0.01, 'traj30')]
            rr += [r['den_W0'] / x for x in r['null_dens'] if x > 0]
    chk('4.4 all draws median', float(np.median(rr)), 24.1, 1)
    chk('4.4 all draws 5%', float(np.quantile(rr, 0.05)), 2.07, 2)
    chk('4.4 all draws 95%', float(np.quantile(rr, 0.95)), 477, 0)

    # ---------------------------------------------------------------- 4.5 top-1 share
    print('\n== 4.5 top-1 share')
    for t, d, e in (('digits10', 'wd0', (.130, .253)), ('digits10', 'wd0.03', (.037, .225)), ('planted', 'wd0.03', (.008, .013))):
        v = [cs[(t, d, s, l, 'ef', 'W0', None, 'final')]['top1_share'] for s in SEEDS for l in HID
             if not nets[(t, d, s)]['collapsed']]
        chk(f'4.5 {t} {d} median', float(np.median(v)), e[0], 3)
        chk(f'4.5 {t} {d} max', max(v), e[1], 3)

    # ---------------------------------------------------------------- 4.6 curve
    print('\n== 4.6 curve')
    cur = rd('e8c_curve')
    cnet = [r for r in cur if r['kind'] == 'curve_net']
    print('  curve nets', [(r['seed'], r['eq_test'], r['final_equals_model'], r['n_snapshots']) for r in cnet])
    cr = [r for r in cur if r['kind'] == 'curve']
    chk('curve rows', len(cur), 399, 0)
    e46 = {0.0: (1, 1.000, 1.000, 1.000, 1.000, -.002, .119), 0.1: (.0209, .093, .881, .764, .961, .001, .130),
           0.2: (3.9e-4, .065, .934, .812, 1.019, .001, .130), 0.3: (7.4e-6, .062, .968, .834, 1.063, .001, .123),
           0.5: (2.6e-9, .058, 1.015, .868, 1.120, .001, .124), 0.7: (9.1e-13, .054, 1.032, .871, 1.148, .001, .127),
           1.0: (6.0e-18, .050, 1.026, .869, 1.152, .001, .132)}
    allk = []
    for fr, e in e46.items():
        sel = [r for r in cr if abs(r['frac'] - fr) < 1e-9 and r['hidden']]
        w0 = [r for r in sel if r['reference'] == 'W0']
        wn = [r for r in sel if r['reference'] == 'W0null']
        a_t = sel[0]['a_t']
        chk(f'curve {fr} a_t', float(f'{a_t:.3g}') if fr in (0.1,) else (float(f'{a_t:.2g}') if a_t < 1 else a_t), e[0], 20)
        chk(f'curve {fr} cplain', np.mean([r['c_plain'] for r in w0]), e[1], 3)
        ck = [r['c_kfac'] for r in w0]
        chk(f'curve {fr} ckfac', np.mean(ck), e[2], 3)
        chk(f'curve {fr} ckfac min', min(ck), e[3], 3)
        chk(f'curve {fr} ckfac max', max(ck), e[4], 3)
        chk(f'curve {fr} cplain null', np.mean([r['c_plain'] for r in wn]), e[5], 3)
        chk(f'curve {fr} ckfac null', np.mean([r['c_kfac'] for r in wn]), e[6], 3)
    for fr in sorted({r['frac'] for r in cr}):
        sel = [r for r in cr if r['frac'] == fr and r['hidden'] and r['reference'] == 'W0']
        allk.append((fr, np.mean([r['c_kfac'] for r in sel]), np.mean([r['c_plain'] for r in sel])))
    print('  all fractions (frac, c_kfac, c_plain):', [(round(a, 1), round(b, 3), round(c, 3)) for a, b, c in allk])
    after = [b for a, b, c in allk if a >= 0.2]
    chk('curve c_kfac from 20% min', min(after), 0.93, 2)
    chk('curve c_kfac from 20% max', max(after), 1.03, 2)
    cpl = [c for a, b, c in allk if a >= 0.1]
    print('  c_plain from 10% on: min', min(cpl), 'max', max(cpl))

    # ---------------------------------------------------------------- 6 collapsed
    print('\n== 6 collapsed')
    col = sorted(k for k, n in nets.items() if n['collapsed'])
    print('  collapsed', col)
    chk('collapsed count', len(col), 15, 0)
    for s, e in ((2, .495), (6, .506), (9, .505), (7, .593)):
        chk(f'planted wd0.03 seed {s} train', nets[('planted', 'wd0.03', s)]['train_acc'], e, 3)
    chk('planted 7 test', nets[('planted', 'wd0.03', 7)]['test'], .595, 3)
    e8 = sum(n['test'] < {'digits10': 0.2, 'planted': 0.6, 'global': 0.6}[k[0]] for k, n in nets.items())
    chk('E8a rule count', e8, 16, 0)
    # collapsed-net W magnitude and moment sizes
    for k in col:
        if k[0] == 'planted':
            v = [cs[(k[0], k[1], k[2], l, 'plain', 'W0', None, None)]['num'] for l in HID]
            print('  ', k, 'num <W,W0> hidden', [f'{x:.2e}' for x in v])
    print('  diverged nets', sum(n['diverged'] for n in nets.values()))

    # ---------------------------------------------------------------- 5 costs
    print('\n== 5 costs')
    print('  training CPU-min', sum(n['train_s'] for n in nets.values()) / 60, 'final', sum(n['final_s'] for n in nets.values()) / 60,
          'total', sum(n['total_s'] for n in nets.values()) / 60, 'steps', sum(n['steps'] for n in nets.values()))
    chk('steps total', sum(n['steps'] for n in nets.values()), 400000, 0)

    print(f'\nchecked {NCHK[0]} numbers; mismatches {len(MISM)}')
    for m in MISM:
        print('  ', m)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
