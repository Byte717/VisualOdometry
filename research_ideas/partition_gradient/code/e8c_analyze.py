"""E8c analysis (SPEC_E8c.md): every number of RESULT_E8c.md, from results/e8c_*.jsonl (and E8a's records for the
built-in check, read through the fields e8c_run.py stored next to each net).

Run from code/: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e8c_analyze.py [--fig]
--fig also writes figures/e8c_curve.png and its data figures/e8c_curve.csv (exploratory curve).

Statistics: per net, the mean over the 4 hidden-to-hidden layers l = 1..4 of c(W_0) - c(W_0'); paired over
final seeds with common.paired_ci (one list of per-seed differences). Marks in units of c:
REAL mean >= 0.5 and CI lower > 0; ARTIFACT CI upper < 0.2; UNCLEAR otherwise.
Primary reading: collapsed nets (train accuracy < chance + 0.05) are left out and reported apart; the all-net
reading is printed beside it.
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TASKS = ['digits10', 'planted', 'global']
DECAYS = ['wd0', 'wd0.001', 'wd0.01', 'wd0.03']
HIDDEN = (1, 2, 3, 4)
SEEDS = list(range(10))


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'REAL'
    if ci['hi'] < 0.2:
        return 'ARTIFACT'
    return 'UNCLEAR'


def fmt(ci, with_mark=True):
    s = f"{ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] {ci['wins']}/{ci['n']}"
    return s + (' ' + mark(ci) if with_mark else '')


def load():
    nets, cs = {}, {}
    files = ['e8c_nets_a', 'e8c_nets_b']
    codes = defaultdict(int)
    n_rows = 0
    code_err = []
    undefined = []
    for name in files:
        for r in C.read_jsonl(name):
            n_rows += 1
            codes[r.get('code')] += 1
            if r['kind'] == 'net':
                if 'error' in r:
                    code_err.append(r)
                    continue
                key = (r['task'], r['decay_id'], r['seed'])
                assert key not in nets, key
                nets[key] = r
            elif r['kind'] == 'c':
                key = (r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'],
                       r['window'])
                assert key not in cs, key
                cs[key] = r
                if 'error' in r:
                    undefined.append(r)
    return nets, cs, dict(codes), n_rows, code_err, undefined


def per_net(cs, task, did, s, metric, delta, window, layers=HIDDEN):
    """(mean c(W0), mean c(W0'), d) over the given layers; None if any value is undefined."""
    a, b = [], []
    for l in layers:
        r0 = cs.get((task, did, s, l, metric, 'W0', delta, window))
        r1 = cs.get((task, did, s, l, metric, 'W0null', delta, window))
        if r0 is None or r1 is None or r0['value'] is None or r1['value'] is None:
            return None
        a.append(r0['value'])
        b.append(r1['value'])
    return float(np.mean(a)), float(np.mean(b)), float(np.mean(a) - np.mean(b))


def cell(nets, cs, task, did, metric, delta, window, layers=HIDDEN, which='noncollapsed'):
    """Paired CI over seeds. which: 'noncollapsed', 'all', 'collapsed'. Returns (ci or None, n_undef, cW0, cW0n)."""
    ds, a, b = [], [], []
    n_undef = 0
    for s in SEEDS:
        n = nets.get((task, did, s))
        if n is None:
            continue
        if which == 'noncollapsed' and n['collapsed']:
            continue
        if which == 'collapsed' and not n['collapsed']:
            continue
        if which == 'e8a_rule' and n['test'] < {'digits10': 0.2, 'planted': 0.6, 'global': 0.6}[task]:
            continue
        v = per_net(cs, task, did, s, metric, delta, window, layers)
        if v is None:
            n_undef += 1
            continue
        a.append(v[0])
        b.append(v[1])
        ds.append(v[2])
    if not ds:
        return None, n_undef, None, None
    return C.paired_ci(ds), n_undef, float(np.mean(a)), float(np.mean(b))


def line(nets, cs, task, did, metric, delta, window, layers=HIDDEN, which='noncollapsed', marked=True):
    ci, nu, a, b = cell(nets, cs, task, did, metric, delta, window, layers, which)
    if ci is None:
        return f'no defined nets (undefined {nu})', None
    s = f'c(W0) {a:+.3f}  c(W0\') {b:+.3f}  d {fmt(ci, marked)}'
    if nu:
        s += f'  (undefined nets left out: {nu})'
    return s, ci


def null_family(nets_primary, cs_primary):
    """Exploratory (e8c_nulls.py): K null references per net; marks of HE12-HE14 under each null draw."""
    rows = []
    for name in ('e8c_nulls_a', 'e8c_nulls_b'):
        if os.path.exists(os.path.join(C.RESULTS, name + '.jsonl')):
            rows += C.read_jsonl(name)
    if not rows:
        print('\n== Exploratory null family: no records')
        return
    nets = {(r['task'], r['decay_id'], r['seed']): r for r in rows if r['kind'] == 'net' and 'error' not in r}
    errs = [r for r in rows if r['kind'] == 'net' and 'error' in r]
    cn = {(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['delta'], r['window']): r
          for r in rows if r['kind'] == 'cnull'}
    K = rows[0].get('n_null') or max(r['n_null'] for r in rows if 'n_null' in r)
    print(f'\n== Exploratory (not pre-registered): {K} null references per net, W0\'(k) = init seed 50000 + 1000 k + s '
          f'(k = 0 is the pre-registered null)')
    print('  code', sorted({r['code'] for r in rows}), 'nets', len(nets), 'errors', len(errs), 'test equal to E8a',
          sum(n['eq_test_e8a'] for n in nets.values()), '/', len(nets),
          'collapsed flags equal to the primary run',
          sum(n['collapsed'] == nets_primary[k]['collapsed'] for k, n in nets.items()), '/', len(nets))
    specs = [('kfac', 0.01, 'traj30', 'HE12 c_KFAC traj30 0.01')] + \
        [('kfac', dl, w, f'HE13 c_KFAC {w} {dl:g}') for w in ('traj30', 'final') for dl in (0.0, 1e-3, 1e-2, 1e-1)
         if not (w == 'traj30' and dl == 0.01)] + \
        [('tf', None, 'final', 'HE14 c_TF'), ('ef', None, 'final', 'HE14 c_EF'),
         ('tf_exact', None, 'final', 'c_TFx (expl.)'), ('plain', None, None, 'c_plain')]

    def net_arrays(t, d, s, met, dl, w):
        """(c(W0) layer-mean, array over k of null layer-means) or None."""
        a, b = [], []
        for l in HIDDEN:
            r = cn.get((t, d, s, l, met, dl, w))
            if r is None or r['value_W0'] is None or any(v is None for v in r['null_values']):
                return None
            a.append(r['value_W0'])
            b.append(r['null_values'])
        return float(np.mean(a)), np.mean(np.array(b), 0)

    # consistency with the primary run: own W0 and k = 0 must reproduce the primary records
    worst, n_cmp = 0.0, 0
    for (t, d, s, l, met, dl, w), r in cn.items():
        for ref, v in (('W0', r['value_W0']), ('W0null', r['null_values'][0])):
            p = cs_primary.get((t, d, s, l, met, ref, dl, w))
            if p is None or p['value'] is None or v is None:
                continue
            n_cmp += 1
            worst = max(worst, abs(v - p['value']) / max(abs(p['value']), 1e-300))
    print(f'  own W0 and k = 0 against the primary records: {n_cmp} values, max relative difference {worst:.2e}')
    for t in TASKS:
        for d in DECAYS:
            sel = [s for s in SEEDS if (t, d, s) in nets and not nets[(t, d, s)]['collapsed']]
            if not sel:
                continue
            print(f'  {t} {d} (non-collapsed nets: {len(sel)})')
            for met, dl, w, lab in specs:
                per = [net_arrays(t, d, s, met, dl, w) for s in sel]
                per = [p for p in per if p is not None]
                if not per:
                    print(f'    {lab:26s} undefined')
                    continue
                cw = np.array([p[0] for p in per])
                nl = np.array([p[1] for p in per])  # nets x K
                marks = defaultdict(int)
                for k in range(nl.shape[1]):
                    marks[mark(C.paired_ci(list(cw - nl[:, k])))] += 1
                ci_e = C.paired_ci(list(cw - nl.mean(1)))
                sd_net = np.std(nl, 1, ddof=1)
                z = (cw - nl.mean(1)) / sd_net
                frac_ge = float((nl >= cw[:, None]).mean())
                sd_w = cw.std(ddof=1) if len(cw) > 1 else float('nan')
                sd_null_k = nl.std(0, ddof=1) if len(cw) > 1 else np.full(nl.shape[1], np.nan)
                disp = int((sd_null_k <= sd_w).sum())
                print(f'    {lab:26s} null draws whose between-net sd <= that of c(W0): {disp}/{nl.shape[1]} '
                      f'(median between-net sd of a null draw {np.nanmedian(sd_null_k):.3f})')
                print(f'    {lab:26s} marks over {nl.shape[1]} null draws: REAL {marks["REAL"]}, UNCLEAR '
                      f'{marks["UNCLEAR"]}, ARTIFACT {marks["ARTIFACT"]} | c(W0) mean {cw.mean():+.3f}, between-net sd '
                      f'{cw.std(ddof=1) if len(cw) > 1 else float("nan"):.3f} | null layer-mean: mean {nl.mean():+.3f}, '
                      f'median within-net sd {np.median(sd_net):.3f} | z median {np.median(z):.1f} '
                      f'[min {z.min():.1f}] | share of null draws >= c(W0) {frac_ge:.3f} | c(W0) - mean_k c(W0\'(k)): '
                      f'{fmt(ci_e)}')
    # HE13 as a whole under each null draw
    print('  HE13 under each null draw (same k in all six cells, delta > 0): count of draws where all six are REAL')
    for t in ('digits10', 'planted'):
        sel = [s for s in SEEDS if (t, 'wd0.03', s) in nets and not nets[(t, 'wd0.03', s)]['collapsed']]
        allreal = 0
        Kd = None
        cells = [(w, dl) for w in ('traj30', 'final') for dl in (1e-3, 1e-2, 1e-1)]
        arr = {}
        for w, dl in cells:
            per = [net_arrays(t, 'wd0.03', s, 'kfac', dl, w) for s in sel]
            arr[(w, dl)] = (np.array([p[0] for p in per]), np.array([p[1] for p in per]))
            Kd = arr[(w, dl)][1].shape[1]
        for k in range(Kd):
            if all(mark(C.paired_ci(list(arr[c][0] - arr[c][1][:, k]))) == 'REAL' for c in cells):
                allreal += 1
        print(f'    {t}: {allreal}/{Kd}')
    print('  |W0|_M^2 / |W0\'(k)|_M^2 (K-FAC 0.01 traj30), all hidden layers, non-collapsed nets and all k: '
          'median [5%, 95%]')
    for t in TASKS:
        for d in DECAYS:
            rr = []
            for s in SEEDS:
                if (t, d, s) not in nets or nets[(t, d, s)]['collapsed']:
                    continue
                for l in HIDDEN:
                    r = cn[(t, d, s, l, 'kfac', 0.01, 'traj30')]
                    rr += [r['den_W0'] / x for x in r['null_dens'] if x > 0]
            if rr:
                print(f'    {t} {d}: {np.median(rr):.2f} [{np.quantile(rr, 0.05):.2f}, {np.quantile(rr, 0.95):.2f}]')


def main(argc: int, *argv: str) -> int:
    nets, cs, codes, n_rows, code_err, undefined = load()
    print('E8c analysis; analysis code identity', C.code_identity(os.path.abspath(__file__)))
    print('run code identities (rows):', codes)
    print('rows', n_rows, 'nets', len(nets), 'code errors', len(code_err), 'metric rows with undefined value',
          len(undefined))
    st = C.read_jsonl('e8c_selftest')
    print('selftest rows', len(st), 'all ok', all(r['ok'] for r in st), 'code', sorted({r['code'] for r in st}))
    print('selftest worst: trace vs sqrt rel', max(r['rel_diff'] for r in st if r['test'] == 'trace_vs_sqrt'),
          '| per-example grad rel', max(r['worst_rel'] for r in st if r['test'] == 'per_example_grad'),
          '| exact vs 400 draws (den) rel', max(r['rel_den'] for r in st if r['test'] == 'tf_exact_vs_mc400'))

    # ------------------------------------------------------------------ built-in check
    print('\n== Built-in check: retrained nets vs E8a records (e8a_sgd_a / e8a_sgd_b)')
    keys = sorted(nets)
    exp = [(t, d, s) for t in TASKS for d in DECAYS for s in SEEDS]
    print('expected nets', len(exp), 'present', sum(k in nets for k in exp), 'E8a row found',
          sum(nets[k]['e8a_found'] for k in keys))
    for f in ('eq_test', 'eq_val', 'eq_train_acc', 'eq_train_loss'):
        print(f'  {f}: {sum(bool(nets[k].get(f)) for k in keys)}/{len(keys)}')
    eqc = [r['eq_e8a'] for r in cs.values() if r['metric'] == 'kfac_e8apath' and r['reference'] == 'W0']
    print(f'  c_l by E8a\'s own path (sqrt_pair, fp32) equal to the recorded c_l: {sum(eqc)}/{len(eqc)} layers')
    rel, eq32, n = [], 0, 0
    for k in keys:
        net = nets[k]
        for l in range(6):
            r = cs[(k[0], k[1], k[2], l, 'kfac', 'W0', 0.01, 'traj30')]
            c8 = net['e8a_c'][l]
            if r['value'] is None:
                continue
            n += 1
            eq32 += float(np.float32(r['value'])) == c8
            if c8 != 0:
                rel.append(abs(r['value'] - c8) / abs(c8))
    print(f'  trace form c_KFAC(W0; 0.01, traj30) vs E8a c_l: fp32-equal {eq32}/{n}; max relative difference '
          f'{max(rel):.2e} (median {np.median(rel):.2e}); fp32 unit roundoff 6.0e-08')
    for coll in (False, True):
        rel2, eq2, n2, und = [], 0, 0, 0
        for k in keys:
            net = nets[k]
            if net['collapsed'] != coll:
                continue
            for l in range(6):
                r = cs[(k[0], k[1], k[2], l, 'kfac', 'W0', 0.01, 'traj30')]
                c8 = net['e8a_c'][l]
                if r['value'] is None:
                    und += 1
                    continue
                n2 += 1
                eq2 += float(np.float32(r['value'])) == c8
                if c8 != 0:
                    rel2.append(abs(r['value'] - c8) / abs(c8))
        print(f'    {"collapsed" if coll else "non-collapsed"} nets: fp32-equal {eq2}/{n2}, undefined {und}, '
              f'max relative difference {max(rel2) if rel2 else float("nan"):.2e}')
    exact_ab = []
    for k in keys:
        for l in range(6):
            for ref in ('W0', 'W0null'):
                r1 = cs[(k[0], k[1], k[2], l, 'kfac', ref, 0.01, 'traj30')]
                r2 = cs[(k[0], k[1], k[2], l, 'kfac_e8apath', ref, 0.01, 'traj30')]
                if r1['value'] is not None and r2['value'] is not None and r2['value'] != 0:
                    exact_ab.append(abs(r1['value'] - r2['value']) / abs(r2['value']))
    print(f'  trace form vs E8a path on the same moments, both references: max relative difference '
          f'{max(exact_ab):.2e} over {len(exact_ab)} layer values')
    for coll in (False, True):
        ab = []
        for k in keys:
            if nets[k]['collapsed'] != coll:
                continue
            for l in range(6):
                for ref in ('W0', 'W0null'):
                    r1 = cs[(k[0], k[1], k[2], l, 'kfac', ref, 0.01, 'traj30')]
                    r2 = cs[(k[0], k[1], k[2], l, 'kfac_e8apath', ref, 0.01, 'traj30')]
                    if r1['value'] is not None and r2['value'] is not None and r2['value'] != 0:
                        ab.append(abs(r1['value'] - r2['value']) / abs(r2['value']))
        print(f'    {"collapsed" if coll else "non-collapsed"} nets: max relative difference '
              f'{max(ab) if ab else float("nan"):.2e} over {len(ab)} layer values')
    c8c, relp = [], []
    for k in keys:
        if not nets[k]['collapsed']:
            continue
        for l in range(6):
            c8 = nets[k]['e8a_c'][l]
            p = cs[(k[0], k[1], k[2], l, 'plain', 'W0', None, None)]['value']
            c8c.append(abs(c8))
            relp.append(abs(c8 - p) / max(abs(p), 1e-300))
    print(f'  collapsed nets: E8a c_l max |c_l| {max(c8c):.2e}; relative difference to c_plain(W0): median '
          f'{np.median(relp):.3f}, max {max(relp):.1f} ({len(relp)} layers)')
    md = [(r['mean_diag_Sg'], r['mean_diag_Sh'], nets[(r['task'], r['decay_id'], r['seed'])]['collapsed'])
          for r in cs.values()
          if r['metric'] == 'kfac' and r['window'] == 'traj30' and r['reference'] == 'W0' and r['delta'] == 0.01]
    for coll in (False, True):
        sel = [x for x in md if x[2] == coll]
        small = [x for x in sel if 0.01 * min(x[0], x[1]) < 1e-10]
        print(f'  {"collapsed" if coll else "non-collapsed"} nets: layers with 0.01 x mean diag(S_g or S_h, traj30) '
              f'< 1e-10 (near sqrt_pair\'s 1e-12 eigenvalue clamp): {len(small)}/{len(sel)}; smallest 0.01 x mean '
              f'diag(S_g) {0.01 * min(x[0] for x in sel):.3e}, of S_h {0.01 * min(x[1] for x in sel):.3e}')

    # ------------------------------------------------------------------ collapsed nets
    print('\n== Collapsed nets (train accuracy < chance + 0.05)')
    for t in TASKS:
        for d in DECAYS:
            col = [s for s in SEEDS if (t, d, s) in nets and nets[(t, d, s)]['collapsed']]
            if col:
                tra = [round(nets[(t, d, s)]['train_acc'], 3) for s in col]
                print(f'  {t} {d}: seeds {col} (train acc {tra})')
    print('  total collapsed', sum(n['collapsed'] for n in nets.values()))
    print('  E8a\'s test-based rule (test < chance + 0.10) on the same nets:',
          sum(n['test'] < {'digits10': 0.2, 'planted': 0.6, 'global': 0.6}[n['task']] for n in nets.values()))
    print('  undefined metric rows by (task, decay, metric):')
    ud = defaultdict(int)
    for r in undefined:
        ud[(r['task'], r['decay_id'], r['metric'], r['collapsed'])] += 1
    for k in sorted(ud):
        print('   ', k, ud[k])

    # ------------------------------------------------------------------ HE12
    print('\n== HE12 (primary): d = c_KFAC(W0; 0.01, traj30) - c_KFAC(W0\'; 0.01, traj30), decay 3e-2, '
          'hidden layers 1-4')
    he12 = {}
    for t in TASKS:
        s, ci = line(nets, cs, t, 'wd0.03', 'kfac', 0.01, 'traj30', marked=(t != 'global'))
        he12[t] = ci
        print(f'  {t:9s} non-collapsed: {s}' + ('  (not marked: all collapsed)' if t == 'global' and ci is None
                                                 else ''))
        s2, _ = line(nets, cs, t, 'wd0.03', 'kfac', 0.01, 'traj30', which='all', marked=(t != 'global'))
        print(f'  {t:9s} all nets     : {s2}' + ('  (reported, not marked)' if t == 'global' else ''))
        s3, _ = line(nets, cs, t, 'wd0.03', 'kfac', 0.01, 'traj30', which='collapsed', marked=False)
        print(f'  {t:9s} collapsed    : {s3}')
        s4, _ = line(nets, cs, t, 'wd0.03', 'kfac', 0.01, 'traj30', which='e8a_rule', marked=False)
        print(f'  {t:9s} E8a\'s test rule (test >= chance + 0.10) instead: {s4}')

    # ------------------------------------------------------------------ HE13
    print('\n== HE13: the HE12 difference at every delta and both windows, decay 3e-2 (non-collapsed nets)')
    for t in TASKS:
        marks = []
        for w in ('traj30', 'final'):
            for dl in (0.0, 1e-3, 1e-2, 1e-1):
                s, ci = line(nets, cs, t, 'wd0.03', 'kfac', dl, w, marked=(t != 'global'))
                if dl != 0.0 and ci is not None:
                    marks.append(mark(ci))
                print(f'  {t:9s} {w:6s} delta {dl:g}: {s}' + ('  (reported only)' if dl == 0.0 else ''))
        if t != 'global':
            ok = len(marks) == 6 and all(m == 'REAL' for m in marks)
            print(f'  {t:9s} HE13 {"holds" if ok else "does not hold"}: marks at delta>0 = {marks}')
        for w in ('traj30', 'final'):
            for dl in (0.0, 1e-3, 1e-2, 1e-1):
                s, _ = line(nets, cs, t, 'wd0.03', 'kfac', dl, w, which='all', marked=False)
                print(f'  {t:9s} {w:6s} delta {dl:g} all nets: {s}')

    # ------------------------------------------------------------------ HE14
    print('\n== HE14: exact Fisher, decay 3e-2 (non-collapsed nets); c_EF (true labels), c_TF (8 draws)')
    for t in TASKS:
        for met in ('tf', 'ef', 'tf_exact'):
            s, ci = line(nets, cs, t, 'wd0.03', met, None, 'final', marked=(t != 'global'))
            lab = {'tf': 'c_TF ', 'ef': 'c_EF ', 'tf_exact': 'c_TFx (exploratory, exact expectation)'}[met]
            print(f'  {t:9s} {lab}: {s}')
            s2, _ = line(nets, cs, t, 'wd0.03', met, None, 'final', which='all', marked=False)
            print(f'  {t:9s} {lab} all nets: {s2}')

    # ------------------------------------------------------------------ descriptive at other decays
    print('\n== Descriptive (SPEC section 3, last item): every decay, hidden layers 1-4, non-collapsed nets')
    a_T = {}
    for k, n in nets.items():
        a_T[(k[0], k[1])] = n['a_T']
    items = [('plain', None, None, 'c_plain'), ('kfac', 0.01, 'traj30', 'c_KFAC traj30 0.01'),
             ('kfac', 0.01, 'final', 'c_KFAC final 0.01'), ('tf', None, 'final', 'c_TF'),
             ('ef', None, 'final', 'c_EF'), ('tf_exact', None, 'final', 'c_TFx (expl.)')]
    for t in TASKS:
        for d in DECAYS:
            print(f'  {t} {d} (a_T {a_T[(t, d)]:.3g}):')
            for met, dl, w, lab in items:
                s, _ = line(nets, cs, t, d, met, dl, w)
                print(f'    {lab:20s} {s}')

    # ------------------------------------------------------------------ first and output layers
    print('\n== First (l = 0) and output (l = 5) layers apart (single layer per net; non-collapsed nets)')
    for t in TASKS:
        for d in DECAYS:
            for l in (0, 5):
                parts = []
                for met, dl, w, lab in items[:5]:
                    ci, nu, a, b = cell(nets, cs, t, d, met, dl, w, layers=(l,))
                    parts.append(f'{lab.split()[0] + (" " + lab.split()[1] if met == "kfac" else "")}: '
                                 + (f'{a:+.2f}/{b:+.2f} d {fmt(ci)}' if ci else 'none'))
                print(f'  {t} {d} l={l}: ' + ' | '.join(parts))

    # ------------------------------------------------------------------ per layer at 3e-2 (secondary)
    print('\n== Per hidden layer at decay 3e-2 (secondary): mean over non-collapsed nets of c_KFAC(W0) / '
          'c_KFAC(W0\') (0.01, traj30) and paired d')
    for t in TASKS:
        for l in HIDDEN:
            ci, nu, a, b = cell(nets, cs, t, 'wd0.03', 'kfac', 0.01, 'traj30', layers=(l,))
            print(f'  {t} l={l}: ' + (f'{a:+.3f} / {b:+.3f}  d {fmt(ci)}' if ci else 'none'))

    # ------------------------------------------------------------------ null spread
    print('\n== Spread of single-layer null projections c_KFAC(W0\'; 0.01, traj30), hidden layers, '
          'non-collapsed nets')
    for t in TASKS:
        for d in DECAYS:
            v = [cs[(t, d, s, l, 'kfac', 'W0null', 0.01, 'traj30')]['value'] for s in SEEDS for l in HIDDEN
                 if (t, d, s) in nets and not nets[(t, d, s)]['collapsed']
                 and cs[(t, d, s, l, 'kfac', 'W0null', 0.01, 'traj30')]['value'] is not None]
            w = [cs[(t, d, s, l, 'kfac', 'W0', 0.01, 'traj30')]['value'] for s in SEEDS for l in HIDDEN
                 if (t, d, s) in nets and not nets[(t, d, s)]['collapsed']
                 and cs[(t, d, s, l, 'kfac', 'W0', 0.01, 'traj30')]['value'] is not None]
            if v:
                print(f'  {t} {d}: null median {np.median(v):+.3f}, median |null| {np.median(np.abs(v)):.3f}, '
                      f'null range [{min(v):+.3f}, {max(v):+.3f}]; own W0 median {np.median(w):+.3f}, '
                      f'range [{min(w):+.3f}, {max(w):+.3f}]; n {len(v)}')

    # ------------------------------------------------------------------ EF dominance
    print('\n== c_EF: share of the largest single example in sum_i (d_i^T W0 h_i)^2 (hidden layers, '
          'non-collapsed), median [max]')
    for t in TASKS:
        for d in DECAYS:
            v = [cs[(t, d, s, l, 'ef', 'W0', None, 'final')].get('top1_share') for s in SEEDS for l in HIDDEN
                 if (t, d, s) in nets and not nets[(t, d, s)]['collapsed']]
            v = [x for x in v if x is not None]
            if v:
                print(f'  {t} {d}: {np.median(v):.3f} [{max(v):.3f}]')

    # ------------------------------------------------------------------ 8-draw TF equal to EF?
    print('\n== c_TF (8 draws) equal to c_EF (relative difference < 1e-12) in all 6 layers and both references; '
          'share of examples whose 8 drawn labels all equal the true label is not stored, so the count is of nets')
    for t in TASKS:
        for d in DECAYS:
            eqn, nn_ = 0, 0
            for s in SEEDS:
                if (t, d, s) not in nets or nets[(t, d, s)]['collapsed']:
                    continue
                nn_ += 1
                ok = True
                for l in range(6):
                    for ref in ('W0', 'W0null'):
                        a = cs[(t, d, s, l, 'tf', ref, None, 'final')]['value']
                        b = cs[(t, d, s, l, 'ef', ref, None, 'final')]['value']
                        if a is None or b is None or abs(a - b) > 1e-12 * max(abs(b), 1e-300):
                            ok = False
                eqn += ok
            if nn_:
                print(f'  {t} {d}: {eqn}/{nn_} non-collapsed nets')

    # ------------------------------------------------------------------ metric norm of W0 vs W0'
    print('\n== Secondary diagnostic: |W0|_M^2 / |W0\'|_M^2 = den(W0) / den(W0\') in the K-FAC metric (0.01, traj30), '
          'hidden layers, non-collapsed nets: median [min, max]')
    for t in TASKS:
        for d in DECAYS:
            rr = [cs[(t, d, s, l, 'kfac', 'W0', 0.01, 'traj30')]['den'] /
                  cs[(t, d, s, l, 'kfac', 'W0null', 0.01, 'traj30')]['den']
                  for s in SEEDS for l in HIDDEN if (t, d, s) in nets and not nets[(t, d, s)]['collapsed']]
            if rr:
                print(f'  {t} {d}: {np.median(rr):.2f} [{min(rr):.2f}, {max(rr):.2f}]')

    # ------------------------------------------------------------------ verdict summary
    print('\n== Verdict summary (non-collapsed nets)')
    for t in ('digits10', 'planted'):
        ci = he12[t]
        print(f'  HE12 {t}: {fmt(ci) if ci else "none"}')
    for t in ('digits10', 'planted'):
        for met in ('tf', 'ef'):
            ci, nu, a, b = cell(nets, cs, t, 'wd0.03', met, None, 'final')
            print(f'  HE14 {met} {t}: {fmt(ci) if ci else "none"}')

    # ------------------------------------------------------------------ exploratory: many null references
    null_family(nets, cs)

    # ------------------------------------------------------------------ costs
    tr_s = sum(n['train_s'] for n in nets.values())
    tot = sum(n['total_s'] for n in nets.values())
    fin = sum(n['final_s'] for n in nets.values())
    ts = sorted(n['t'] for n in nets.values())
    print(f'\n== Costs: {len(nets)} nets; training {tr_s / 60:.1f} CPU-min; final-window/Fisher measurement '
          f'{fin / 60:.2f} CPU-min; total per-net time {tot / 60:.1f} CPU-min; net rows written {ts[0]} .. {ts[-1]}')
    steps = sum(n['steps'] for n in nets.values())
    print(f'  optimiser steps {steps}')
    for name in ('e8c_nulls_a', 'e8c_nulls_b'):
        if os.path.exists(os.path.join(C.RESULTS, name + '.jsonl')):
            nr = [r for r in C.read_jsonl(name) if r['kind'] == 'net']
            tt = sorted(r['t'] for r in nr)
            print(f'  {name}: {len(nr)} nets, {sum(r["total_s"] for r in nr) / 60:.1f} CPU-min (training '
                  f'{sum(r["train_s"] for r in nr) / 60:.1f}), rows written {tt[0]} .. {tt[-1]}')
    cur = C.read_jsonl('e8c_curve')
    tt = sorted(r['t'] for r in cur)
    print(f'  e8c_curve: rows written {tt[0]} .. {tt[-1]}')
    tt = sorted(r['t'] for r in st)
    print(f'  e8c_selftest: rows written {tt[0]} .. {tt[-1]}')

    # ------------------------------------------------------------------ exploratory curve
    print('\n== Exploratory: digits10, decay 3e-2, seeds 0-2, weights at every 10% of the steps, in the final '
          'net\'s traj30 metric (delta 0.01); mean over seeds and hidden layers 1-4')
    cur = C.read_jsonl('e8c_curve')
    cn = [r for r in cur if r['kind'] == 'curve_net']
    print('  curve nets', [(r['seed'], r.get('eq_test'), r.get('final_equals_model'), r.get('n_snapshots'),
                            r.get('error')) for r in cn], 'code', sorted({r['code'] for r in cur}))
    cr = [r for r in cur if r['kind'] == 'curve']
    steps_ = sorted({r['step'] for r in cr})
    table = []
    for stp in steps_:
        sel = [r for r in cr if r['step'] == stp and r['hidden']]
        row = dict(step=stp, frac=sel[0]['frac'], a_t=sel[0]['a_t'])
        for ref in ('W0', 'W0null'):
            for q in ('c_plain', 'c_kfac'):
                v = [r[q] for r in sel if r['reference'] == ref and r[q] is not None]
                row[f'{q}_{ref}'] = float(np.mean(v))
                row[f'{q}_{ref}_min'] = float(np.min(v))
                row[f'{q}_{ref}_max'] = float(np.max(v))
        table.append(row)
        print(f"  step {stp:5d} a_t {row['a_t']:.3g}: c_plain(W0) {row['c_plain_W0']:+.3f}  "
              f"c_KFAC(W0) {row['c_kfac_W0']:+.3f} [{row['c_kfac_W0_min']:+.3f}, {row['c_kfac_W0_max']:+.3f}]  "
              f"c_plain(W0') {row['c_plain_W0null']:+.3f}  c_KFAC(W0') {row['c_kfac_W0null']:+.3f}")
    if '--fig' in argv:
        os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
        cpath = os.path.join(ROOT, 'figures', 'e8c_curve.csv')
        with open(cpath, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            for row in table:
                w.writerow(row)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        x = [r['frac'] for r in table]
        ax.plot(x, [r['c_kfac_W0'] for r in table], 'o-', color='#c0392b', label='c_KFAC(W_0)')
        ax.fill_between(x, [r['c_kfac_W0_min'] for r in table], [r['c_kfac_W0_max'] for r in table],
                        color='#c0392b', alpha=0.15, lw=0, label='c_KFAC(W_0): min-max of 12 layer values')
        ax.plot(x, [r['c_plain_W0'] for r in table], 's-', color='#2c7fb8', label='c_plain(W_0)')
        ax.plot(x, [r['a_t'] for r in table], 'k:', label='a_t (recurrence)')
        ax.plot(x, [r['c_kfac_W0null'] for r in table], 'o--', color='#c0392b', alpha=0.5, mfc='none',
                label="c_KFAC(W_0') null")
        ax.plot(x, [r['c_plain_W0null'] for r in table], 's--', color='#2c7fb8', alpha=0.5, mfc='none',
                label="c_plain(W_0') null")
        ax.axhline(0, color='0.7', lw=0.8)
        ax.set_xlabel('fraction of training steps')
        ax.set_ylabel('c (mean of layers 1-4, seeds 0-2)')
        ax.set_title('E8c exploratory: digits10, SGD decay 3e-2, final net\'s K-FAC metric', fontsize=9)
        ax.legend(fontsize=7, loc='center right')
        fig.tight_layout()
        ppath = os.path.join(ROOT, 'figures', 'e8c_curve.png')
        fig.savefig(ppath, dpi=130)
        print('  figure', ppath, 'data', cpath)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
