"""E8c review round 2: recompute every number of RESULT_E8c.md (repaired version) from the builder's JSONL.

Own code. Only common.paired_ci (statistics, frozen) and common.code_identity are imported from the project; nothing
from the builder's e8c_*.py. The RESULT's tables are parsed from the markdown and compared token by token with my own
values; the numbers in running text are listed by hand below (section, label, printed text, my value).

A printed number "matches" when my value rounds to it at the printed precision; "rounding" when it is off by at most
one unit of the last printed digit; anything else is a mismatch.

Run from this folder: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py
"""
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))
CODE = os.path.join(PG, 'code')
RES = os.path.join(PG, 'results')
sys.path.insert(0, CODE)
import common as C  # noqa: E402  (paired_ci, code_identity only)

TASKS = ['digits10', 'planted', 'global']
DEC = ['wd0', 'wd0.001', 'wd0.01', 'wd0.03']
DEC_LABEL = {'0': 'wd0', '1e-3': 'wd0.001', '1e-2': 'wd0.01', '3e-2': 'wd0.03'}
HID = (1, 2, 3, 4)
SEEDS = range(10)
NUM = re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?')
MARK = re.compile(r'\b(REAL|UNCLEAR|ARTIFACT)\b')


def rd(name):
    with open(os.path.join(RES, name + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


# ----------------------------------------------------------------------------- comparison bookkeeping
RESULTS = []  # (section, label, printed, mine, status)


def num_status(tok, val):
    """'ok' / 'rounding' / 'MISMATCH' for one printed numeric token against my value."""
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return 'MISMATCH'
    p = float(tok)
    if 'e' in tok:
        mant, ex = tok.split('e')
        dec = len(mant.split('.')[1]) if '.' in mant else 0
        unit = 10 ** (int(ex) - dec)
    else:
        dec = len(tok.split('.')[1]) if '.' in tok else 0
        unit = 10 ** (-dec)
    err = abs(val - p)
    if err <= 0.5 * unit * (1 + 1e-9) + 1e-15:
        return 'ok'
    if err <= 1.0 * unit * (1 + 1e-9):
        return 'rounding'
    return 'MISMATCH'


def T(sec, label, printed, val):
    """One number in running text."""
    st = num_status(printed, val)
    RESULTS.append((sec, label, printed, val, st))


def W(sec, label, printed, mine):
    """One word or exact string."""
    RESULTS.append((sec, label, printed, mine, 'ok' if printed == mine else 'MISMATCH'))


def row_cmp(sec, label, cells_printed, mine_tokens):
    """cells_printed: the value cells of a markdown row (strings); mine_tokens: list of numbers and mark words in
    the same order as they appear in the printed cells."""
    toks = []
    for c in cells_printed:
        for m in re.finditer(r'(REAL|UNCLEAR|ARTIFACT)|([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)', c):
            toks.append(m.group(1) or m.group(2))
    if len(toks) != len(mine_tokens):
        RESULTS.append((sec, label + ' (token count)', len(toks), len(mine_tokens), 'MISMATCH'))
        print('  TOKENS', label, toks, mine_tokens)
        return
    for i, (t, v) in enumerate(zip(toks, mine_tokens)):
        if t in ('REAL', 'UNCLEAR', 'ARTIFACT'):
            W(sec, f'{label} [{i}]', t, v)
        else:
            T(sec, f'{label} [{i}]', t, v)


def table_rows(text, header_start):
    """Rows (lists of cells) of the markdown table whose header line starts with header_start."""
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(header_start))
    out = []
    for l in lines[i + 2:]:
        if not l.startswith('|'):
            break
        out.append([c.strip() for c in l.strip().strip('|').split('|')])
    return out


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'REAL'
    if ci['hi'] < 0.2:
        return 'ARTIFACT'
    return 'UNCLEAR'


def ci_tokens(ci, with_mark=True, with_wins=True):
    t = [ci['mean'], ci['lo'], ci['hi']]
    if with_wins:
        t += [ci['wins'], ci['n']]
    if with_mark:
        t.append(mark(ci))
    return t


# ----------------------------------------------------------------------------- load
def load():
    nets, cs, undef, codes = {}, {}, [], defaultdict(int)
    nrows = {}
    for name in ('e8c_nets_a', 'e8c_nets_b'):
        rows = rd(name)
        nrows[name] = len(rows)
        for r in rows:
            codes[r.get('code')] += 1
            if r['kind'] == 'net':
                assert 'error' not in r
                k = (r['task'], r['decay_id'], r['seed'])
                assert k not in nets
                nets[k] = r
            else:
                k = (r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'],
                     r['window'])
                assert k not in cs
                cs[k] = r
                if r['value'] is None:
                    undef.append(r)
                    assert 'error' in r
    return nets, cs, undef, dict(codes), nrows


def main(argc: int, *argv: str) -> int:
    text = open(os.path.join(PG, 'RESULT_E8c.md')).read()
    nets, cs, undef, codes, nrows = load()
    print('rows', nrows, 'nets', len(nets), 'c rows', len(cs), 'undefined', len(undef), 'codes', codes)

    def coll(t, d, s):
        return nets[(t, d, s)]['collapsed']

    def pn(t, d, s, met, dl, w, layers=HID):
        a, b = [], []
        for l in layers:
            r0, r1 = cs[(t, d, s, l, met, 'W0', dl, w)], cs[(t, d, s, l, met, 'W0null', dl, w)]
            if r0['value'] is None or r1['value'] is None:
                return None
            a.append(r0['value'])
            b.append(r1['value'])
        return float(np.mean(a)), float(np.mean(b)), float(np.mean(a)) - float(np.mean(b))

    def sel(t, d, which):
        out = []
        for s in SEEDS:
            n = nets[(t, d, s)]
            if which == 'nc' and n['collapsed']:
                continue
            if which == 'e8a' and n['test'] < {'digits10': 0.2, 'planted': 0.6, 'global': 0.6}[t]:
                continue
            out.append(s)
        return out

    def cell(t, d, met, dl, w, layers=HID, which='nc'):
        a, b, ds, nu = [], [], [], 0
        for s in sel(t, d, which):
            v = pn(t, d, s, met, dl, w, layers)
            if v is None:
                nu += 1
                continue
            a.append(v[0]); b.append(v[1]); ds.append(v[2])
        if not ds:
            return None, nu, None, None
        return C.paired_ci(ds), nu, float(np.mean(a)), float(np.mean(b))

    # =========================================================== section 1: identities, counts
    S = '1'
    T(S, 'selftest rows', '18', len(rd('e8c_selftest')))
    T(S, 'nets_a rows', '12560', nrows['e8c_nets_a'])
    T(S, 'nets_b rows', '6280', nrows['e8c_nets_b'])
    T(S, 'curve rows', '399', len(rd('e8c_curve')))
    T(S, 'nulls_a rows', '3920', len(rd('e8c_nulls_a')))
    T(S, 'nulls_b rows', '1960', len(rd('e8c_nulls_b')))
    run_paths = [os.path.join(CODE, f) for f in ('e8c_run.py', 'common.py', 'e6c_kfac.py', 'e6d_alloc.py',
                                                  'e7a_sweep.py', 'e7b_lib.py', 'e8a_run.py')]
    W(S, 'run code identity (recomputed now)', '5cc76c9b6e15c834', C.code_identity(*run_paths))
    W(S, 'null code identity (recomputed now)', '54952bd46117b134',
      C.code_identity(*(run_paths + [os.path.join(CODE, 'e8c_nulls.py')])))
    W(S, 'analysis identity', '3f32a425c5f29625', C.code_identity(os.path.join(CODE, 'e8c_analyze.py')))
    W(S, 'repair analysis identity', '4fe46d8e8369dc94', C.code_identity(os.path.join(CODE, 'e8c_r1_analyze.py')))
    codes_rows = {r['code'] for n in ('e8c_selftest', 'e8c_nets_a', 'e8c_nets_b', 'e8c_curve') for r in rd(n)}
    W(S, 'code on selftest/net/curve rows', "['5cc76c9b6e15c834']", str(sorted(codes_rows)))
    W(S, 'code on null rows', "['54952bd46117b134']",
      str(sorted({r['code'] for n in ('e8c_nulls_a', 'e8c_nulls_b') for r in rd(n)})))
    T(S, 'undefined rows', '772', len(undef))
    T(S, 'undefined rows in non-collapsed nets', '0', sum(not r['collapsed'] for r in undef))
    T(S, 'undefined rows whose error is not "undefined:"', '0',
      sum(not r['error'].startswith('undefined') for r in undef))

    # =========================================================== section 2: built-in checks against E8a's own records
    S = '2'
    e8a = {}
    for name in ('e8a_sgd_a', 'e8a_sgd_b'):
        for r in rd(name):
            if r['kind'] == 'net' and 'error' not in r:
                e8a[(r['task'], r['decay_id'], r['seed'])] = r
    keys = sorted(nets)
    T(S, 'nets found in E8a', '120', sum(k in e8a for k in keys))
    for f in ('test', 'val', 'train_acc', 'train_loss'):
        T(S, f'{f} equal to E8a (own comparison)', '120', sum(nets[k][f] == e8a[k][f] for k in keys))
    eqc = 0
    for k in keys:
        for l in range(6):
            eqc += cs[k + (l, 'kfac_e8apath', 'W0', 0.01, 'traj30')]['value'] == e8a[k]['c'][l]
    T(S, 'E8a path c_l bit-equal to E8a record c_l (layers)', '720', eqc)
    stats = {}
    for cl in (False, True):
        eq, n, und, rel = 0, 0, 0, []
        for k in keys:
            if nets[k]['collapsed'] != cl:
                continue
            for l in range(6):
                v = cs[k + (l, 'kfac', 'W0', 0.01, 'traj30')]['value']
                c8 = e8a[k]['c'][l]
                if v is None:
                    und += 1
                    continue
                n += 1
                eq += float(np.float32(v)) == c8
                if c8 != 0:
                    rel.append(abs(v - c8) / abs(c8))
        stats[cl] = (eq, n, und, max(rel))
    T(S, 'non-collapsed fp32-equal', '630', stats[False][0])
    T(S, 'non-collapsed layers', '630', stats[False][1])
    T(S, 'non-collapsed max rel', '5.7e-8', stats[False][3])
    T(S, 'collapsed fp32-equal', '0', stats[True][0])
    T(S, 'collapsed defined', '46', stats[True][1])
    T(S, 'collapsed undefined', '44', stats[True][2])
    T(S, 'collapsed max rel', '87', stats[True][3])
    small, ncl_layers = 0, 0
    absc8, relp = [], []
    for k in keys:
        if not nets[k]['collapsed']:
            continue
        for l in range(6):
            ncl_layers += 1
            r = cs[k + (l, 'kfac', 'W0', 0.01, 'traj30')]
            small += 0.01 * min(r['mean_diag_Sg'], r['mean_diag_Sh']) < 1e-10
            c8 = e8a[k]['c'][l]
            p = cs[k + (l, 'plain', 'W0', None, None)]['value']
            absc8.append(abs(c8))
            relp.append(abs(c8 - p) / max(abs(p), 1e-300))
    T(S, 'collapsed layers', '90', ncl_layers)
    T(S, 'collapsed layers with 0.01 mean diag < 1e-10', '90', small)
    T(S, 'collapsed max |E8a c_l|', '4.8e-9', max(absc8))
    T(S, 'collapsed median rel diff E8a c_l vs c_plain (%)', '1.1', 100 * float(np.median(relp)))
    mins = min(0.01 * cs[k + (l, 'kfac', 'W0', 0.01, 'traj30')]['mean_diag_Sg'] for k in keys
               if not nets[k]['collapsed'] for l in range(6))
    T(S, 'non-collapsed smallest 0.01 mean diag S_g', '2.1e-12', mins)
    ab = []
    for k in keys:
        if nets[k]['collapsed']:
            continue
        for l in range(6):
            for ref in ('W0', 'W0null'):
                v1 = cs[k + (l, 'kfac', ref, 0.01, 'traj30')]['value']
                v2 = cs[k + (l, 'kfac_e8apath', ref, 0.01, 'traj30')]['value']
                if v1 is not None and v2 not in (None, 0):
                    ab.append(abs(v1 - v2) / abs(v2))
    T(S, 'trace vs E8a path, non-collapsed values', '1260', len(ab))
    T(S, 'trace vs E8a path max rel', '5.9e-8', max(ab))
    st = rd('e8c_selftest')
    T(S, 'selftest trace vs sqrt', '3.4e-15', max(r['rel_diff'] for r in st if r['test'] == 'trace_vs_sqrt'))
    T(S, 'selftest per-example grad', '2.1e-13', max(r['worst_rel'] for r in st if r['test'] == 'per_example_grad'))
    T(S, 'selftest exact vs 400 draws (%)', '3.5',
      100 * max(r['rel_den'] for r in st if r['test'] == 'tf_exact_vs_mc400'))
    W(S, 'selftest all ok', 'True', str(all(r['ok'] for r in st)))
    # null family reproduces primary values
    nul = rd('e8c_nulls_a') + rd('e8c_nulls_b')
    nn = {(r['task'], r['decay_id'], r['seed']): r for r in nul if r['kind'] == 'net'}
    cn = {(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['delta'], r['window']): r
          for r in nul if r['kind'] == 'cnull'}
    ncmp, worst = 0, 0.0
    for (t, d, s, l, met, dl, w), r in cn.items():
        for ref, v in (('W0', r['value_W0']), ('W0null', r['null_values'][0])):
            p = cs[(t, d, s, l, met, ref, dl, w)]['value']
            if p is None or v is None:
                continue
            ncmp += 1
            worst = max(worst, abs(v - p))
    T(S, 'null family values compared', '10984', ncmp)
    T(S, 'null family max abs difference', '0', worst)
    T(S, 'null family nets with E8a test', '120', sum(nn[k]['test'] == e8a[k]['test'] for k in nn))
    T(S, 'null family collapsed flags = primary', '120', sum(nn[k]['collapsed'] == nets[k]['collapsed'] for k in nn))
    # null seeds independent: all distinct, none equal to a training seed
    allns = [x for r in nn.values() for x in r['null_seeds']]
    W(S, 'null seeds: 400 distinct per task-decay, disjoint from 0-9', 'True',
      str(all(len({x for k, r in nn.items() if k[:2] == (t, d) for x in r['null_seeds']}) == 400
              for t in TASKS for d in DEC) and not (set(allns) & set(range(10)))))
    cur = rd('e8c_curve')
    cnets = [r for r in cur if r['kind'] == 'curve_net']
    W(S, 'curve nets test = E8a, last snapshot = final', 'True',
      str(all(r['test'] == e8a[('digits10', 'wd0.03', r['seed'])]['test'] and r['final_equals_model']
              for r in cnets) and len(cnets) == 3))

    # =========================================================== section 3: HE12
    S = '3 HE12'
    rows = table_rows(text, '| task | nets | mean c(W_0) |')
    for r in rows:
        t = r[0]
        if t == 'global':
            ci, nu, a, b = cell(t, 'wd0.03', 'kfac', 0.01, 'traj30')
            W(S, 'global undefined', 'None', str(ci))
            T(S, 'global collapsed nets', '10', sum(coll(t, 'wd0.03', s) for s in SEEDS))
            continue
        ci, nu, a, b = cell(t, 'wd0.03', 'kfac', 0.01, 'traj30')
        row_cmp(S, t, r[1:6], [ci['n'], a, b] + ci_tokens(ci))
    ci, nu, a, b = cell('planted', 'wd0.03', 'kfac', 0.01, 'traj30', which='all')
    for tok, v in zip(['+3.631', '+1.876', '+5.548', '8', '8'], ci_tokens(ci, with_mark=False)):
        T(S, 'planted all nets', tok, v)
    T(S, 'planted all nets: undefined', '2', nu)
    W(S, 'planted all nets mark', 'REAL', mark(ci))
    T(S, 'planted seed 6 d', '0.000', pn('planted', 'wd0.03', 6, 'kfac', 0.01, 'traj30')[2])
    ci, nu, a, b = cell('planted', 'wd0.03', 'kfac', 0.01, 'traj30', which='e8a')
    for tok, v in zip(['+3.859', '+2.028', '+6.091', '6', '6'], ci_tokens(ci, with_mark=False)):
        T(S, 'planted E8a rule', tok, v)
    W(S, 'E8a rule drops planted seed 7 as well', 'True',
      str(7 not in sel('planted', 'wd0.03', 'e8a') and 7 in sel('planted', 'wd0.03', 'nc')))
    ci, nu, a, b = cell('digits10', 'wd0.03', 'kfac', 0.01, 'traj30', which='all')
    W(S, 'digits10 all nets same as non-collapsed', 'True', str(ci['n'] == 10 and nu == 0))
    ci, nu, a, b = cell('planted', 'wd0.03', 'kfac', 0.01, 'traj30')
    T(S, 'planted mean c(W0\') caution', '-2.94', b)

    # =========================================================== HE13
    S = '3 HE13'
    rows = table_rows(text, '| task | window | delta 0 (reported only) |')
    he13 = {}
    for r in rows:
        t, w = r[0], r[1]
        toks = []
        for dl in (0.0, 1e-3, 1e-2, 1e-1):
            ci, nu, a, b = cell(t, 'wd0.03', 'kfac', dl, w)
            toks += ci_tokens(ci)
            he13[(t, w, dl)] = mark(ci)
        row_cmp(S, f'{t} {w}', r[2:], toks)
    for t in ('digits10', 'planted'):
        W(S, f'{t} holds (6 cells delta>0 REAL)', 'True',
          str(all(he13[(t, w, dl)] == 'REAL' for w in ('traj30', 'final') for dl in (1e-3, 1e-2, 1e-1))))
        W(S, f'{t} delta 0 REAL', 'True', str(all(he13[(t, w, 0.0)] == 'REAL' for w in ('traj30', 'final'))))
    for t, lo, hi in (('digits10', '1.016', '1.080'), ('planted', '1.188', '1.216')):
        v = [cell(t, 'wd0.03', 'kfac', dl, w)[2] for w in ('traj30', 'final') for dl in (0.0, 1e-3, 1e-2, 1e-1)]
        T(S, f'{t} c(W0) min over delta/window', lo, min(v))
        T(S, f'{t} c(W0) max over delta/window', hi, max(v))

    # =========================================================== HE14
    S = '3 HE14'
    rows = table_rows(text, '| task | metric | mean c(W_0) | mean c(W_0\') |')
    for r in rows:
        t, met = r[0], {'c_TF': 'tf', 'c_EF': 'ef'}[r[1]]
        ci, nu, a, b = cell(t, 'wd0.03', met, None, 'final')
        row_cmp(S, f'{t} {r[1]}', r[2:6], [a, b] + ci_tokens(ci))
    for met, toks in (('tf', ['+2.991', '+0.775', '+5.723', '8', '10']), ('ef', ['+2.932', '+0.690', '+5.666', '8',
                                                                                  '10'])):
        ci, nu, a, b = cell('planted', 'wd0.03', met, None, 'final', which='all')
        for tok, v in zip(toks, ci_tokens(ci, with_mark=False)):
            T(S, f'planted all nets {met}', tok, v)
    for t, toks in (('digits10', ['+1.054', '+0.932', '+1.174']), ('planted', ['+4.298', '+1.461', '+7.585'])):
        ci, nu, a, b = cell(t, 'wd0.03', 'tf_exact', None, 'final')
        for tok, v in zip(toks, ci_tokens(ci, with_mark=False, with_wins=False)):
            T(S, f'{t} c_TFx', tok, v)
        a_tf = cell(t, 'wd0.03', 'tf', None, 'final')[2]
        W(S, f'{t} c_TFx within 0.03 of c_TF in c(W0)', 'True', str(abs(a - a_tf) <= 0.03))

    # =========================================================== descriptive table
    S = '3 descriptive'
    rows = table_rows(text, '| task, decay (a_T) |')
    metrics = [('plain', None, None), ('kfac', 0.01, 'traj30'), ('tf', None, 'final'), ('ef', None, 'final')]
    for r in rows:
        m_ = re.match(r'(\w+), ([0-9e-]+) \(([0-9.e-]+)', r[0])
        t, d = m_.group(1), DEC_LABEL[m_.group(2)]
        T(S, f'{t} {d} a_T', m_.group(3), nets[(t, d, 0)]['a_T'])
        nm = re.search(r'; (\d+) nets\)', r[0])
        if nm:
            T(S, f'{t} {d} non-collapsed nets', nm.group(1), len(sel(t, d, 'nc')))
        if 'undefined' in r[1]:
            W(S, f'{t} {d} undefined', 'True', str(all(cell(t, d, *mm)[0] is None for mm in metrics)))
            continue
        toks = []
        for met, dl, w in metrics:
            ci, nu, a, b = cell(t, d, met, dl, w)
            toks += [a, ci['mean'], mark(ci)]
        row_cmp(S, f'{t} {d}', r[1:], toks)
    # bullets
    ex = {}
    for t in TASKS:
        for d in DEC:
            ci, nu, a, b = cell(t, d, 'plain', None, None)
            if ci is not None:
                ex[(t, d)] = a - nets[(t, d, 0)]['a_T']
    for d, tok in zip(DEC, ['0.012', '0.069', '0.067', '0.048']):
        T(S, f'c_plain - a_T digits10 {d}', tok, ex[('digits10', d)])
    T(S, 'c_plain - a_T elsewhere: max', '0.037', max(v for k, v in ex.items() if k[0] != 'digits10'))
    vals = [cell(t, d, *mm)[2] for t in TASKS for d in ('wd0.01', 'wd0.03') for mm in metrics[1:]
            if cell(t, d, *mm)[0] is not None]
    T(S, 'decays 1e-2,3e-2: min c(W0) 3 metrics', '0.89', min(vals))
    T(S, 'decays 1e-2,3e-2: max c(W0) 3 metrics', '1.22', max(vals))
    v13 = [cell(t, 'wd0.001', *mm)[2] for t in TASKS for mm in metrics[1:] if not (t == 'global' and mm[0] != 'kfac')]
    T(S, 'decay 1e-3 min', '0.94', min(v13))
    T(S, 'decay 1e-3 max', '1.32', max(v13))
    T(S, 'decay 1e-3 global TF', '0.65', cell('global', 'wd0.001', 'tf', None, 'final')[2])
    T(S, 'decay 1e-3 global EF', '0.65', cell('global', 'wd0.001', 'ef', None, 'final')[2])
    T(S, 'decay 0 planted K-FAC', '1.41', cell('planted', 'wd0', 'kfac', 0.01, 'traj30')[2])
    T(S, 'decay 0 global K-FAC', '2.04', cell('global', 'wd0', 'kfac', 0.01, 'traj30')[2])
    T(S, 'decay 0 planted exact (TF)', '0.80', cell('planted', 'wd0', 'tf', None, 'final')[2])
    T(S, 'decay 0 planted exact (EF)', '0.80', cell('planted', 'wd0', 'ef', None, 'final')[2])
    T(S, 'decay 0 global TF', '0.38', cell('global', 'wd0', 'tf', None, 'final')[2])
    T(S, 'decay 0 global EF', '0.43', cell('global', 'wd0', 'ef', None, 'final')[2])
    T(S, 'decay 0 digits10 K-FAC', '1.31', cell('digits10', 'wd0', 'kfac', 0.01, 'traj30')[2])
    T(S, 'decay 0 digits10 TF', '1.36', cell('digits10', 'wd0', 'tf', None, 'final')[2])
    T(S, 'decay 0 digits10 EF', '1.36', cell('digits10', 'wd0', 'ef', None, 'final')[2])

    # TF == EF counts (4.5 and descriptive bullet)
    S = '4.5'

    def tf_eq_ef(t, d, s, tol=1e-12):
        n_eq = 0
        for l in range(6):
            for ref in ('W0', 'W0null'):
                a = cs[(t, d, s, l, 'tf', ref, None, 'final')]['value']
                b = cs[(t, d, s, l, 'ef', ref, None, 'final')]['value']
                n_eq += a is not None and b is not None and abs(a - b) <= tol * max(abs(b), 1e-300)
        return n_eq

    eqtab = {}
    for t in TASKS:
        for d in DEC:
            ss = sel(t, d, 'nc')
            if ss:
                eqtab[(t, d)] = ([tf_eq_ef(t, d, s) for s in ss], len(ss))
    W(S, 'digits10 wd0: TF = EF in all 12 values', '10/10',
      f"{sum(x == 12 for x in eqtab[('digits10', 'wd0')][0])}/{eqtab[('digits10', 'wd0')][1]}")
    others = {k: v for k, v in eqtab.items() if k != ('digits10', 'wd0')}
    W(S, 'every other cell: nets equal in all 12 values', '0',
      str(sum(sum(x == 12 for x in v[0]) for v in others.values())))
    W(S, 'every other cell: nets equal in none of 12 (tol 1e-12) = all nets', 'True',
      str(all(all(x == 0 for x in v[0]) for v in others.values())))
    W(S, 'planted 3e-2 denominator', '7', str(eqtab[('planted', 'wd0.03')][1]))
    W(S, 'global 1e-2 denominator', '8', str(eqtab[('global', 'wd0.01')][1]))
    W(S, 'other cells with 10 nets', 'True',
      str(all(v[1] == 10 for k, v in others.items() if k not in (('planted', 'wd0.03'), ('global', 'wd0.01')))))
    med = []
    for (t, d), v in others.items():
        dif = [abs(pn(t, d, s, 'tf', None, 'final')[0] - pn(t, d, s, 'ef', None, 'final')[0])
               for s in sel(t, d, 'nc')]
        med.append(float(np.median(dif)))
    T(S, 'median |TF-EF| lowest cell', '0.012', min(med))
    T(S, 'median |TF-EF| highest cell', '0.130', max(med))
    T(S, 'digits10 wd0 c_TFx', '1.286', cell('digits10', 'wd0', 'tf_exact', None, 'final')[2])
    T(S, 'digits10 wd0 c_EF', '1.357', cell('digits10', 'wd0', 'ef', None, 'final')[2])
    for t, a1, a2 in (('digits10', '1.086', '1.081'), ('planted', '1.221', '1.222')):
        T(S, f'{t} 3e-2 c_TF', a1, cell(t, 'wd0.03', 'tf', None, 'final')[2])
        T(S, f'{t} 3e-2 c_TFx', a2, cell(t, 'wd0.03', 'tf_exact', None, 'final')[2])

    def top1(t, d):
        v = [cs[(t, d, s, l, 'ef', 'W0', None, 'final')].get('top1_share') for s in sel(t, d, 'nc') for l in HID]
        v = [x for x in v if x is not None]
        return float(np.median(v)), max(v)
    for t, d, a1, a2 in (('digits10', 'wd0', '0.130', '0.253'), ('digits10', 'wd0.03', '0.037', '0.225'),
                         ('planted', 'wd0.03', '0.008', '0.013')):
        m1, m2 = top1(t, d)
        T(S, f'top1 share {t} {d} median', a1, m1)
        T(S, f'top1 share {t} {d} max', a2, m2)
    # closing paragraph: 3.7% and 0.8%
    T('closing', 'top1 digits10 3e-2 (%)', '3.7', 100 * top1('digits10', 'wd0.03')[0])
    T('closing', 'top1 planted 3e-2 (%)', '0.8', 100 * top1('planted', 'wd0.03')[0])

    # =========================================================== 4.1
    S = '4.1'
    rows = table_rows(text, '| task | layer | c_KFAC traj30 0.01 |')
    for r in rows:
        t, l = r[0], int(r[1])
        toks = []
        for met, dl, w in [('kfac', 0.01, 'traj30'), ('tf', None, 'final'), ('ef', None, 'final')]:
            ci, nu, a, b = cell(t, 'wd0.03', met, dl, w, layers=(l,))
            toks += [a, b, ci['mean'], mark(ci)]
        ci, nu, a, b = cell(t, 'wd0.03', 'plain', None, None, layers=(l,))
        toks += [a, b]
        row_cmp(S, f'{t} l={l}', r[2:], toks)
    v = []
    for met, dl, w in [('kfac', 0.01, 'traj30'), ('tf', None, 'final'), ('ef', None, 'final')]:
        v.append(cell('digits10', 'wd0.03', met, dl, w, layers=(0,))[2])
    T(S, 'digits10 input layer min (0.37)', '0.37', min(v))
    T(S, 'digits10 input layer max (0.65)', '0.65', max(v))

    # =========================================================== 4.2
    S = '4.2'
    for t, cw, dd in (('digits10', ['0.999', '1.051', '0.999', '1.147'], None),
                      ('planted', ['0.972', '1.548', '1.314', '1.020'], None)):
        ms, ds = [], []
        for i, l in enumerate(HID):
            ci, nu, a, b = cell(t, 'wd0.03', 'kfac', 0.01, 'traj30', layers=(l,))
            T(S, f'{t} l={l} c(W0)', cw[i], a)
            ms.append(mark(ci)); ds.append(ci['mean'])
        if t == 'digits10':
            W(S, 'digits10 per-layer marks', "['REAL', 'REAL', 'REAL', 'REAL']", str(ms))
            T(S, 'digits10 per-layer d min', '0.843', min(ds))
            T(S, 'digits10 per-layer d max', '1.274', max(ds))
        else:
            W(S, 'planted per-layer marks', "['UNCLEAR', 'REAL', 'REAL', 'UNCLEAR']", str(ms))

    # =========================================================== 4.3 (raw null family)
    S = '4.3'
    v = [cs[('planted', 'wd0.03', s, l, 'kfac', 'W0null', 0.01, 'traj30')]['value'] for s in sel('planted', 'wd0.03',
                                                                                                    'nc') for l in HID]
    T(S, 'planted 3e-2 median |null| single layer', '6.86', float(np.median(np.abs(v))))
    T(S, 'planted 3e-2 null min', '-18.0', min(v))
    T(S, 'planted 3e-2 null max', '+13.4', max(v))
    v = [cs[('digits10', 'wd0.03', s, l, 'kfac', 'W0null', 0.01, 'traj30')]['value'] for s in SEEDS for l in HID]
    T(S, 'digits10 3e-2 median |null|', '0.19', float(np.median(np.abs(v))))

    def fam(t, d, met, dl, w):
        cw, raw, mat = [], [], []
        for s in sel(t, d, 'nc'):
            a, b, c = [], [], []
            ok = True
            for l in HID:
                r = cn[(t, d, s, l, met, dl, w)]
                if r['value_W0'] is None or any(x is None for x in r['null_values']):
                    ok = False
                    break
                nv = np.array(r['null_values'], float)
                nd = np.array(r['null_dens'], float)
                a.append(r['value_W0'])
                b.append(nv)
                c.append(nv * np.sqrt(nd / r['den_W0']))
            if ok:
                cw.append(np.mean(a)); raw.append(np.mean(b, 0)); mat.append(np.mean(c, 0))
        if not cw:
            return None
        return np.array(cw), np.array(raw), np.array(mat)

    def marks_over(cw, nl):
        mk = defaultdict(int)
        for k in range(nl.shape[1]):
            mk[mark(C.paired_ci(list(cw - nl[:, k])))] += 1
        return mk

    rows = table_rows(text, '| task, decay | marks over 40 draws')
    for r in rows:
        t, dlab = [x.strip() for x in r[0].split(',')]
        d = DEC_LABEL[dlab]
        cw, raw, mat = fam(t, d, 'kfac', 0.01, 'traj30')
        mk = marks_over(cw, raw)
        sdn = np.median(raw.std(1, ddof=1))
        z = np.median((cw - raw.mean(1)) / raw.std(1, ddof=1))
        ge = float((raw >= cw[:, None]).mean())
        ci = C.paired_ci(list(cw - raw.mean(1)))
        toks = [mk['REAL'], mk['UNCLEAR'], mk['ARTIFACT'], cw.mean(), cw.std(ddof=1), sdn, z, ge, ci['mean'],
                ci['lo'], ci['hi']]
        if re.search(r'\d+/\d+ REAL', r[6]):
            toks += [ci['wins'], ci['n']]
        toks.append(mark(ci))
        row_cmp(S, f'{t} {d}', r[1:], toks)
        disp = int((raw.std(0, ddof=1) <= cw.std(ddof=1)).sum())
        T(S, f'{t} {d} HE12 null draws as tight as c(W0)', '0', disp)
        if (t, d) == ('planted', 'wd0.03'):
            T(S, 'planted 3e-2 median between-net sd of a null draw', '3.78', float(np.median(raw.std(0, ddof=1))))
            T(S, 'planted 3e-2 c(W0) sd (closing 0.24)', '0.24', cw.std(ddof=1))
            k0 = mark(C.paired_ci(list(cw - raw[:, 0])))
            W(S, 'planted pre-registered draw k=0 is REAL', 'REAL', k0)
            W(S, 'planted short-answer marks 7/31/2', '7/31/2', f"{mk['REAL']}/{mk['UNCLEAR']}/{mk['ARTIFACT']}")
            ci0 = C.paired_ci(list(cw))
            for tok, vv in zip(['+1.213', '+1.059', '+1.381', '7', '7'], ci_tokens(ci0, with_mark=False)):
                T(S, 'N4 planted c(W0) against 0', tok, vv)
            T(S, 'closing raw null sd about 4', '4', float(np.median(raw.std(1, ddof=1))))
    # HE13 under each raw draw
    cells6 = [(w, dl) for w in ('traj30', 'final') for dl in (1e-3, 1e-2, 1e-1)]
    for t, tok in (('digits10', '40'), ('planted', '5')):
        arr = {c: fam(t, 'wd0.03', 'kfac', c[1], c[0]) for c in cells6}
        n_ok = sum(all(mark(C.paired_ci(list(arr[c][0] - arr[c][1][:, k]))) == 'REAL' for c in cells6)
                   for k in range(40))
        T(S, f'HE13 under each raw draw {t}', tok, n_ok)
        n_okm = sum(all(mark(C.paired_ci(list(arr[c][0] - arr[c][2][:, k]))) == 'REAL' for c in cells6)
                    for k in range(40))
        T('4.3b', f'HE13 under each matched draw {t}', '40', n_okm)
    # HE14 under each raw draw
    for t, met, exp in (('digits10', 'tf', (40, 0, 0)), ('digits10', 'ef', (40, 0, 0)), ('planted', 'tf', (3, 36, 1)),
                        ('planted', 'ef', (4, 34, 2))):
        cw, raw, mat = fam(t, 'wd0.03', met, None, 'final')
        mk = marks_over(cw, raw)
        W(S, f'HE14 {met} {t} raw marks R/U/A', '/'.join(map(str, exp)),
          f"{mk['REAL']}/{mk['UNCLEAR']}/{mk['ARTIFACT']}")
        mkm = marks_over(cw, mat)
        W('4.3b', f'HE14 {met} {t} matched REAL', '40', str(mkm['REAL']))
        if t == 'planted':
            ci = C.paired_ci(list(cw - raw.mean(1)))
            exp_ci = {'tf': ['+6.718', '+0.172', '+15.442', '5', '7'], 'ef': ['+6.935', '+0.588', '+15.388', '6', '7']}
            for tok, vv in zip(exp_ci[met], ci_tokens(ci, with_mark=False)):
                T(S, f'planted {met} against mean null', tok, vv)
            T(S, f'planted {met} null grand mean', '-5.5', raw.mean())
            T(S, f'planted {met} median within-net sd', '27', float(np.median(raw.std(1, ddof=1))))
            T('closing', f'planted {met} c(W0) between-net sd (0.24)', '0.24', cw.std(ddof=1))

    # =========================================================== 4.3b (norm-matched null)
    S = '4.3b'
    rows = table_rows(text, '| task, decay | metric | sd(null) raw -> matched')
    for r in rows:
        t, dlab = [x.strip() for x in r[0].split(',')]
        d = DEC_LABEL[dlab]
        met, dl, w = {'HE12': ('kfac', 0.01, 'traj30'), 'c_TF': ('tf', None, 'final'),
                      'c_EF': ('ef', None, 'final')}[r[1]]
        cw, raw, mat = fam(t, d, met, dl, w)
        zr = (cw - raw.mean(1)) / raw.std(1, ddof=1)
        zm = (cw - mat.mean(1)) / mat.std(1, ddof=1)
        ge = int((mat >= cw[:, None]).sum())
        mk = marks_over(cw, mat)
        ci = C.paired_ci(list(cw - mat.mean(1)))
        toks = [np.median(raw.std(1, ddof=1)), np.median(mat.std(1, ddof=1)), np.median(zr), zr.min(), np.median(zm),
                zm.min(), ge, mat.size, float((cw - mat.max(1)).min()), mk['REAL'], mk['UNCLEAR'], mk['ARTIFACT']] + \
            ci_tokens(ci)
        row_cmp(S, f'{t} {d} {r[1]}', r[2:], toks)
    # bullets: HE12 metric 40/40 in all 11 cells, no matched null reaches c(W0)
    n_cells, all40, none_ge = 0, True, True
    for t in TASKS:
        for d in DEC:
            g = fam(t, d, 'kfac', 0.01, 'traj30')
            if g is None:
                continue
            n_cells += 1
            cw, raw, mat = g
            all40 &= marks_over(cw, mat)['REAL'] == 40
            none_ge &= int((mat >= cw[:, None]).sum()) == 0
    T(S, 'HE12 cells with null family', '11', n_cells)
    W(S, 'HE12 matched REAL 40/40 in all cells', 'True', str(all40))
    W(S, 'no matched null >= c(W0) in any HE12 cell', 'True', str(none_ge))
    exc = []
    for met in ('tf', 'ef'):
        for t in TASKS:
            for d in DEC:
                g = fam(t, d, met, None, 'final')
                if g is None:
                    continue
                mk = marks_over(g[0], g[2])
                if mk['REAL'] != 40:
                    exc.append(f"{met} {t} {d} {mk['REAL']}/{mk['UNCLEAR']}/{mk['ARTIFACT']}")
    W(S, 'exceptions (TF, EF)', "['tf global wd0 0/40/0', 'ef global wd0 3/37/0']", str(exc))
    T(S, 'global wd0 c_TF c(W0) (0.38)', '0.38', fam('global', 'wd0', 'tf', None, 'final')[0].mean())
    T(S, 'global wd0 c_EF c(W0) (0.43)', '0.43', fam('global', 'wd0', 'ef', None, 'final')[0].mean())
    for met, tok in (('kfac', '0.070'), ('tf', '0.041'), ('ef', '0.012')):
        g = fam('planted', 'wd0.03', met, 0.01 if met == 'kfac' else None, 'traj30' if met == 'kfac' else 'final')
        T(S, f'planted margin {met}', tok, float((g[0] - g[2].max(1)).min()))
    zz = []
    for met in ('kfac', 'tf', 'ef'):
        g = fam('planted', 'wd0.03', met, 0.01 if met == 'kfac' else None, 'traj30' if met == 'kfac' else 'final')
        zz.append(np.median((g[0] - g[2].mean(1)) / g[2].std(1, ddof=1)))
    T(S, 'planted median z min', '2.2', min(zz))
    T(S, 'planted median z max', '2.4', max(zz))
    # the claimed identity: c(W0) vs c_matched(k) <=> metric cosines; check numerically on the records
    # cos_M(W, V) = num / sqrt(den * |W|_M^2); per layer, sign(c(W0) - c_matched(k)) == sign(cos(W0) - cos(W0'k))
    agree, tot = 0, 0
    for (t, d, s, l, met, dl, w), r in cn.items():
        if met != 'kfac' or dl != 0.01 or w != 'traj30' or nets[(t, d, s)]['collapsed']:
            continue
        c0, d0 = r['value_W0'], r['den_W0']
        for cv, dv in zip(r['null_values'], r['null_dens']):
            cm = cv * math.sqrt(dv / d0)
            cos0 = c0 * math.sqrt(d0)  # times the same 1/|W|_M
            cosk = cv * math.sqrt(dv)
            tot += 1
            agree += (c0 > cm) == (cos0 > cosk)
    W(S, 'per-layer: c(W0) > c_matched <=> cos_M(W,W0) > cos_M(W,W0\'k)', f'{tot}/{tot}', f'{agree}/{tot}')

    # =========================================================== 4.4
    S = '4.4'

    def ratios(t, d):
        return [cs[(t, d, s, l, 'kfac', 'W0', 0.01, 'traj30')]['den'] /
                cs[(t, d, s, l, 'kfac', 'W0null', 0.01, 'traj30')]['den'] for s in sel(t, d, 'nc') for l in HID]
    for t, toks in (('digits10', ['1.83', '2.85', '4.48', '4.15']), ('planted', ['2.28', '4.22', '9.88', '30.4']),
                    ('global', ['3.60', '10.0', '30.6'])):
        for d, tok in zip(DEC, toks):
            T(S, f'{t} {d} median ratio', tok, float(np.median(ratios(t, d))))
    rr = ratios('planted', 'wd0.03')
    T(S, 'planted 3e-2 min ratio', '1.35', min(rr))
    T(S, 'planted 3e-2 max ratio', '494', max(rr))
    rr = []
    for s in sel('planted', 'wd0.03', 'nc'):
        for l in HID:
            r = cn[('planted', 'wd0.03', s, l, 'kfac', 0.01, 'traj30')]
            rr += [r['den_W0'] / x for x in r['null_dens'] if x > 0]
    T(S, 'all draws median', '24.05', float(np.median(rr)))
    T(S, 'all draws 5%', '2.07', float(np.quantile(rr, 0.05)))
    T(S, 'all draws 95%', '477', float(np.quantile(rr, 0.95)))

    # =========================================================== 4.6 curve
    S = '4.6'
    cr = [r for r in cur if r['kind'] == 'curve' and r['hidden']]
    T(S, 'curve snapshots', '11', len({r['step'] for r in cr}))
    T(S, 'curve seeds', '3', len({r['seed'] for r in cr}))
    by = defaultdict(lambda: defaultdict(list))
    fr = {}
    for r in cr:
        by[r['step']][(r['reference'], 'p')].append(r['c_plain'])
        by[r['step']][(r['reference'], 'k')].append(r['c_kfac'])
        fr[r['step']] = (r['frac'], r['a_t'])
    rows = table_rows(text, '| fraction | a_t | c_plain(W_0) |')
    for r in rows:
        f = float(r[0])
        stp = next(k for k, v in fr.items() if abs(v[0] - f) < 1e-9)
        b = by[stp]
        assert len(b[('W0', 'k')]) == 12
        toks = [f, fr[stp][1], np.mean(b[('W0', 'p')]), np.mean(b[('W0', 'k')]), min(b[('W0', 'k')]),
                max(b[('W0', 'k')]), np.mean(b[('W0null', 'p')]), np.mean(b[('W0null', 'k')])]
        row_cmp(S, f'frac {r[0]}', r, toks)
    steps = sorted(fr)
    late = [s for s in steps if fr[s][0] >= 0.2 - 1e-9]
    kk = [np.mean(by[s][('W0', 'k')]) for s in steps]
    T(S, 'c_KFAC lowest (0.88)', '0.88', min(kk[1:]))
    W(S, 'lowest at 10%', '0.1', str(round(fr[steps[1 + int(np.argmin(kk[1:]))]][0], 1)))
    T(S, 'short answer c_KFAC from 20% min', '0.93', min(np.mean(by[s][('W0', 'k')]) for s in late))
    T(S, 'short answer c_KFAC from 20% max', '1.03', max(np.mean(by[s][('W0', 'k')]) for s in late))
    T(S, 'c_plain at 10%', '0.093', np.mean(by[steps[1]][('W0', 'p')]))
    T(S, 'a_t at 10%', '0.021', fr[steps[1]][1])
    T(S, 'c_plain from 20% min', '0.050', min(np.mean(by[s][('W0', 'p')]) for s in late))
    T(S, 'c_plain from 20% max', '0.065', max(np.mean(by[s][('W0', 'p')]) for s in late))
    T(S, 'a_t at 20%', '3.9e-4', fr[late[0]][1])
    T(S, 'a_t at end', '6e-18', fr[steps[-1]][1])
    T(S, 'short answer c_plain at end', '0.05', np.mean(by[steps[-1]][('W0', 'p')]))
    # rebuild prediction 2: does c_plain fall like a_t? ratio c_plain / a_t at the end
    print(f'  [info] curve: c_plain - a_t at the end {np.mean(by[steps[-1]][("W0", "p")]) - fr[steps[-1]][1]:.4f}')

    # =========================================================== 5 costs
    S = '5'
    nv = list(nets.values())
    T(S, 'optimiser steps', '400000', sum(n['steps'] for n in nv))
    T(S, 'training CPU-min', '2.1', sum(n['train_s'] for n in nv) / 60)
    T(S, 'final CPU-min', '0.10', sum(n['final_s'] for n in nv) / 60)
    T(S, 'total CPU-min', '2.2', sum(n['total_s'] for n in nv) / 60)
    ts = sorted(n['t'] for n in nv)
    W(S, 'net rows first', '17:46:50', ts[0][-8:])
    W(S, 'net rows last', '17:48:32', ts[-1][-8:])
    stt = sorted(r['t'] for r in st)
    W(S, 'selftest rows', '17:46:22-17:46:27', stt[0][-8:] + '-' + stt[-1][-8:])
    ctt = sorted(r['t'] for r in cur)
    W(S, 'curve rows', '17:47:29-17:47:31', ctt[0][-8:] + '-' + ctt[-1][-8:])
    nr = [r for r in nul if r['kind'] == 'net']
    T(S, 'null CPU-min', '3.8', sum(r['total_s'] for r in nr) / 60)
    T(S, 'null nets', '120', len(nr))
    ntt = sorted(r['t'] for r in nr)
    W(S, 'null rows', '17:52:41-17:55:14', ntt[0][-8:] + '-' + ntt[-1][-8:])

    # =========================================================== 6 collapsed
    S = '6'
    col = sorted(k for k, n in nets.items() if n['collapsed'])
    T(S, 'collapsed nets', '15', len(col))
    W(S, 'planted wd0.03 collapsed seeds', '[2, 6, 9]', str([k[2] for k in col if k[:2] == ('planted', 'wd0.03')]))
    W(S, 'global wd0.01 collapsed seeds', '[0, 8]', str([k[2] for k in col if k[:2] == ('global', 'wd0.01')]))
    T(S, 'global wd0.03 collapsed', '10', len([k for k in col if k[:2] == ('global', 'wd0.03')]))
    T(S, 'other collapsed', '0', len([k for k in col if k[:2] not in (('planted', 'wd0.03'), ('global', 'wd0.01'),
                                                                     ('global', 'wd0.03'))]))
    for s, tok in ((2, '0.495'), (6, '0.506'), (9, '0.505')):
        T(S, f'planted seed {s} train acc', tok, nets[('planted', 'wd0.03', s)]['train_acc'])
    T(S, 'E8a test rule count', '16',
      sum(n['test'] < {'digits10': 0.2, 'planted': 0.6, 'global': 0.6}[n['task']] for n in nv))
    T(S, 'planted seed 7 train', '0.593', nets[('planted', 'wd0.03', 7)]['train_acc'])
    T(S, 'planted seed 7 test', '0.595', nets[('planted', 'wd0.03', 7)]['test'])
    ud = defaultdict(int)
    for r in undef:
        ud[(r['task'], r['decay_id'], 'kfac' if r['metric'].startswith('kfac') else r['metric'])] += 1
    T(S, 'global wd0.03 K-FAC undefined', '560', ud[('global', 'wd0.03', 'kfac')])
    for met in ('ef', 'tf', 'tf_exact'):
        T(S, f'global wd0.03 {met} undefined', '60', ud[('global', 'wd0.03', met)])
    T(S, 'planted wd0.03 K-FAC undefined', '32', ud[('planted', 'wd0.03', 'kfac')])
    W(S, 'planted undefined seeds', '[2, 9]', str(sorted({r['seed'] for r in undef if r['task'] == 'planted'})))
    T(S, 'undefined outside these', '0', len(undef) - 560 - 180 - 32)
    v6 = [r['value'] for k, r in cs.items() if k[:3] == ('planted', 'wd0.03', 6) and k[4] != 'kfac_e8apath']
    W(S, 'planted seed 6 all defined', 'True', str(all(x is not None for x in v6)))
    print(f'  [info] planted seed 6 max |value| {max(abs(x) for x in v6):.3g}')
    T(S, 'diverged', '0', sum(n['diverged'] for n in nv))

    # =========================================================== short answer / closing restatements
    S = 'closing'
    for t, met, tok in (('digits10', 'kfac', '1.05'), ('digits10', 'tf', '1.09'), ('digits10', 'ef', '0.96'),
                        ('planted', 'tf', '1.22'), ('planted', 'ef', '1.21')):
        dl, w = (0.01, 'traj30') if met == 'kfac' else (None, 'final')
        T(S, f'{t} c(W0) {met}', tok, cell(t, 'wd0.03', met, dl, w)[2])
    bb = [cell('digits10', 'wd0.03', met, dl, w)[3] for met, dl, w in metrics[1:]]
    T(S, 'digits10 unrelated init min (0.01)', '0.01', min(bb))
    T(S, 'digits10 unrelated init max (0.05)', '0.05', max(bb))
    T(S, 'global decay 0 K-FAC 2.04', '2.04', cell('global', 'wd0', 'kfac', 0.01, 'traj30')[2])
    T(S, 'global decay 0 TF 0.38', '0.38', cell('global', 'wd0', 'tf', None, 'final')[2])
    T(S, 'c_plain(W0) digits10 3e-2', '0.048', cell('digits10', 'wd0.03', 'plain', None, None)[2])
    W(S, 'short answer: planted raw draws REAL', '7', str(marks_over(*fam('planted', 'wd0.03', 'kfac', 0.01,
                                                                         'traj30')[:2])['REAL']))

    # =========================================================== verdict table (section 9) consistency
    S = '9'
    for t, tok in (('digits10', ['+1.003', '+0.908', '+1.101', '10', '10']),
                   ('planted', ['+4.149', '+2.397', '+6.063', '7', '7'])):
        ci = cell(t, 'wd0.03', 'kfac', 0.01, 'traj30')[0]
        for a, b in zip(tok, ci_tokens(ci, with_mark=False)):
            T(S, f'HE12 {t}', a, b)
    for t, met, tok in (('digits10', 'tf', ['+1.056', '+0.944', '+1.171', '10', '10']),
                        ('planted', 'tf', ['+4.273', '+1.396', '+7.561', '6', '7']),
                        ('digits10', 'ef', ['+0.947', '+0.841', '+1.056', '10', '10']),
                        ('planted', 'ef', ['+4.189', '+1.221', '+7.542', '6', '7'])):
        ci = cell(t, 'wd0.03', met, None, 'final')[0]
        for a, b in zip(tok, ci_tokens(ci, with_mark=False)):
            T(S, f'HE14 {met} {t}', a, b)
        W(S, f'HE14 {met} {t} mark', 'REAL', mark(ci))

    # =========================================================== report
    n_ok = sum(r[4] == 'ok' for r in RESULTS)
    n_rd = sum(r[4] == 'rounding' for r in RESULTS)
    n_mm = sum(r[4] == 'MISMATCH' for r in RESULTS)
    by_sec = defaultdict(lambda: [0, 0, 0])
    for r in RESULTS:
        by_sec[r[0]][{'ok': 0, 'rounding': 1, 'MISMATCH': 2}[r[4]]] += 1
    print('\nper section: ok / rounding / mismatch')
    for k, v in by_sec.items():
        print(f'  {k:14s} {v[0]:4d} {v[1]:3d} {v[2]:3d}')
    print('\nnon-ok items:')
    for r in RESULTS:
        if r[4] != 'ok':
            print(f'  {r[4]:9s} [{r[0]}] {r[1]}: printed {r[2]!r}, mine {r[3]!r}')
    print(f'\nTOTAL checked {len(RESULTS)}: ok {n_ok}, rounding {n_rd}, mismatch {n_mm}')
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
