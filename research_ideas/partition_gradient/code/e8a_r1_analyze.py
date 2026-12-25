"""E8a repair after review round 1: every number in the section "Repair after review round 1" of RESULT_E8a.md.

The numbers in sections 1-8 of RESULT_E8a.md are printed by e8a_analyze.py (unchanged). This script adds:
  R1 (blocking B1)  every Adv_A cell marked HURTS in every setting (SGD and AdamW; values rho 0.05 / 0.1 / 0.2;
                    int8 beta 0.05), the worst primary cell, and Adv_A by a_T at rho 0.1;
  R2 (blocking B2)  the range of the whitened relative erank90 over the SGD cells, with and without the three
                    excluded cells, and the other numbers of section 4.4;
  R3 (N1)  HE1 / HE2 cells that contain collapsed nets, with those nets left out;
  R4 (N4)  check 1 as worded (float32, SPEC formula);
  R5 (N6)  bootstrap-seed and drop-one-tuning-seed robustness of the primary marks and the HE4 pick;
  R6 (N2)  exploratory: AdamW one lr step past the SPEC grid (results/e8a_r1_adamedge.jsonl), cross-checked
           against the reviewer's verify/E8a_r1/adam_edge.jsonl;
  R7 (N3)  exploratory: projection of W on W_0 in the K-FAC and the plain metric, and against a placebo start
           (results/e8a_r1_proj.jsonl), cross-checked against the reviewer's verify/E8a_r1/probes.jsonl; HE3 under
           other hidden-layer sets;
  R8 (N5)  the reviewer's int8 seed-byte probe (verify/E8a_r1/probes.jsonl; read only, not rerun by me);
  R9       costs of the two exploratory repair runs.
Usage (from code/): e8a_r1_analyze.py
Differences in accuracy points, paired per seed, common.paired_ci (bootstrap seed 0 unless stated).
"""
import json
import os

import numpy as np

import common as C
import e8a_analyze as A

ROOT = A.ROOT
VERIFY = os.path.join(ROOT, 'verify', 'E8a_r1')
TASKS, FINAL, TUNE, HIDDEN, CHANCE = A.TASKS, A.FINAL, A.TUNE, A.HIDDEN, A.CHANCE
EXCLUDED_44 = {('planted', 'wd0.03'), ('global', 'wd0.01'), ('global', 'wd0.03')}
SETTINGS = [('values', 0.05), ('values', 0.1), ('values', 0.2), ('bytes_int8', 0.05)]


def section(t):
    A.section(t)


def collapsed(Dd, opt, task, did, s):
    return Dd.get_net(opt, task, did, s)['test'] < CHANCE[task] + 0.10


def diffs(Dd, opt, task, did, a, b, rho=0.1, protocol='values', keep=None):
    d = []
    for s in FINAL:
        if not Dd.ok(opt, task, did, s) or (keep is not None and not keep(s)):
            continue
        d.append(100 * (Dd.acc(opt, task, did, s, a, rho, protocol) - Dd.acc(opt, task, did, s, b, rho, protocol)))
    return d


# ----------------------------------------------------------------------------- R1 (B1)

def r1(Dd):
    section('R1 (blocking B1): Adv_A = seedA - kfac-W, cells marked HURTS in every setting (final seeds)')
    for opt in ('sgd', 'adamw'):
        for prot, k in SETTINGS:
            hurts, worst = [], None
            for task in TASKS:
                for did, lam, aT, lr in Dd.cells[(opt, task)]:
                    ci = C.paired_ci(diffs(Dd, opt, task, did, 'seedA', 'kfac-W', k, prot))
                    if A.mark(ci) == 'HURTS':
                        hurts.append(f'{task} {did} (a_T {A.aT_str(aT)}) {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, '
                                     f'{ci["hi"]:+.2f}]')
                    if worst is None or ci['mean'] < worst[0]:
                        worst = (ci['mean'], task, did, A.mark(ci))
            print(f'{opt} {prot} {k}: HURTS cells {len(hurts)}: ' + ('; '.join(hurts) if hurts else 'none') +
                  f' | lowest mean {worst[0]:+.2f} ({worst[1]} {worst[2]}, {worst[3]})')
    print('\nAdv_A at rho 0.1 (values) by a_T, mean [CI] mark:')
    for opt in ('sgd', 'adamw'):
        for task in TASKS:
            parts = []
            for did, lam, aT, lr in Dd.cells[(opt, task)]:
                ci = C.paired_ci(diffs(Dd, opt, task, did, 'seedA', 'kfac-W'))
                parts.append(f'{did} (a_T {A.aT_str(aT)}) {ci["mean"]:+.2f} {A.mark(ci)}')
            print(f'  {opt} {task}: ' + '; '.join(parts))
    print('\nHE2 (seedA - seed, rho 0.1, SGD): cells with a_T <= 0.1 (nominal) and their marks:')
    for task in TASKS:
        parts = []
        for did, lam, aT, lr in Dd.cells[('sgd', task)]:
            if Dd.nominal[('sgd', task, did)] <= 0.1:
                ci = C.paired_ci(diffs(Dd, 'sgd', task, did, 'seedA', 'seed'))
                parts.append(f'{did} {ci["mean"]:+.1f} {A.mark(ci)}')
        print(f'  {task}: ' + '; '.join(parts))


# ----------------------------------------------------------------------------- R2 (B2)

def cell_mean(Dd, opt, task, did, key):
    nets = [Dd.get_net(opt, task, did, s) for s in FINAL if Dd.ok(opt, task, did, s)]
    vals = [n['layers'][l][key] for n in nets for l in HIDDEN if n['layers'][l][key] is not None]
    return float(np.mean(vals)) if vals else float('nan')


def r2(Dd):
    section('R2 (blocking B2): section 4.4, relative erank90 per SGD cell (mean over hidden layers 0-4, then nets)')
    names = {'rerank_kdW': 'dW', 'rerank_kR': 'R', 'rerank_kW': 'W'}
    keep, excl = [], []
    for task in TASKS:
        for did, lam, aT, lr in Dd.cells[('sgd', task)]:
            for key, nm in names.items():
                v = cell_mean(Dd, 'sgd', task, did, key)
                (excl if (task, did) in EXCLUDED_44 else keep).append((v, task, did, nm))
    n_cells = len({(t, d) for _, t, d, _ in keep})
    lo, hi = min(keep), max(keep)
    print(f'whitened, {n_cells} SGD cells without {sorted(EXCLUDED_44)}: min {lo[0]:.4f} ({lo[1]} {lo[2]} {lo[3]}), '
          f'max {hi[0]:.4f} ({hi[1]} {hi[2]} {hi[3]})')
    ties_lo = [(t, d, m) for v, t, d, m in keep if round(v, 3) == round(lo[0], 3)]
    ties_hi = [(t, d, m) for v, t, d, m in keep if round(v, 3) == round(hi[0], 3)]
    print(f'   cells at the rounded min {lo[0]:.3f}: {ties_lo}; at the rounded max {hi[0]:.3f}: {ties_hi}')
    lo2, hi2 = min(excl), max(excl)
    print(f'whitened, the 3 excluded cells: min {lo2[0]:.4f} ({lo2[1]} {lo2[2]} {lo2[3]}), max {hi2[0]:.4f} '
          f'({hi2[1]} {hi2[2]} {hi2[3]})')
    for v, t, d, m in sorted(excl, key=lambda x: (x[1], x[2], x[3])):
        print(f'   {t} {d} {m}: {v:.3f}')
    over = [(t, d, m, round(v, 3)) for v, t, d, m in excl if (t, d) != ('global', 'wd0.03')]
    print('   collapsed-net cells planted wd0.03 and global wd0.01, max:', max(x[3] for x in over))
    # plain metric: R vs Delta W at decay 0 (per task)
    print('plain metric: cells where rel erank90 of R exceeds that of Delta W at decay 0:')
    for task in TASKS:
        ref = cell_mean(Dd, 'sgd', task, 'wd0', 'rerank_dW')
        bad = [(d, round(cell_mean(Dd, 'sgd', task, d, 'rerank_R'), 3)) for d, *_ in Dd.cells[('sgd', task)]
               if cell_mean(Dd, 'sgd', task, d, 'rerank_R') > ref + 1e-12]
        print(f'   {task}: Delta W at decay 0 {ref:.3f}; cells with R higher: {bad if bad else "none"}')
    print('|R|/|W| (mean over hidden layers and nets) on digits10: ' + ', '.join(
        f'{d} {cell_mean(Dd, "sgd", "digits10", d, "rel_R"):.3f}' for d, *_ in Dd.cells[('sgd', 'digits10')]))


# ----------------------------------------------------------------------------- R3 (N1)

def r3(Dd):
    section('R3 (N1): HE1 / HE2 cells that contain collapsed final-seed nets (dense test < chance + 0.10)')
    for name, a, b in (('HE1', 'seedA', 'kfac-W'), ('HE2', 'seedA', 'seed')):
        for task in TASKS:
            for did, lam, aT, lr in Dd.cells[('sgd', task)]:
                col = [s for s in FINAL if Dd.ok('sgd', task, did, s) and collapsed(Dd, 'sgd', task, did, s)]
                if not col:
                    continue
                full = C.paired_ci(diffs(Dd, 'sgd', task, did, a, b))
                d = diffs(Dd, 'sgd', task, did, a, b, keep=lambda s: s not in col)
                per = {s: round(x, 2) for s, x in zip(FINAL, diffs(Dd, 'sgd', task, did, a, b))}
                line = f'{name} {task} {did}: collapsed seeds {col}; all nets {A.fmt(full)} {A.mark(full)}'
                if d:
                    ci = C.paired_ci(d)
                    line += f'; without them {A.fmt(ci)} {A.mark(ci)}'
                else:
                    line += '; without them: no nets left'
                print(line)
                if name == 'HE2' and d:
                    print(f'   per-seed differences: {per}')


# ----------------------------------------------------------------------------- R4 (N4)

def r4():
    section('R4 (N4): built-in check 1 exactly as worded (W_T = a_T W_0 to relative error < 1e-5, float32 as '
            'trained, a_T from the SPEC formula)')
    rows = C.read_jsonl('e8a_check1')
    for opt in ('sgd', 'adamw'):
        sel = [r for r in rows if r['opt'] == opt and r['dtype'] == 'float32']
        e = [r['max_rel_err'] if opt == 'sgd' else r['max_rel_err_spec'] for r in sel]
        print(f'{opt} float32: {sum(x < 1e-5 for x in e)}/{len(e)} runs pass; worst {max(e):.2e}')
    print('-> check 1 as worded FAILED in float32 (cause: float32 rounding and underflow, see section 2).')


# ----------------------------------------------------------------------------- R5 (N6)

def he4_pick(Dd, task, tune):
    order = {'kfac-W': 0, 'seed': 1, 'seedA': 2}
    cand = []
    for did, lam, aT, lr in Dd.cells[('sgd', task)]:
        for arm in order:
            v = [Dd.acc('sgd', task, did, s, arm, field='val') for s in tune if Dd.ok('sgd', task, did, s)]
            if len(v) == len(tune):
                cand.append((-float(np.mean(v)), lam, order[arm], did, arm, float(np.mean(v))))
    cand.sort()
    return cand[0][3], cand[0][4], cand[0][5]


def r5(Dd):
    section('R5 (N6): robustness. Marks under bootstrap seeds 0-19 of common.paired_ci; HE4 pick without one '
            'tuning seed')
    changed = []
    for name, a, b in (('HE1', 'seedA', 'kfac-W'), ('HE2', 'seedA', 'seed')):
        for task in TASKS:
            for did, lam, aT, lr in Dd.cells[('sgd', task)]:
                d = diffs(Dd, 'sgd', task, did, a, b)
                marks = {A.mark(C.paired_ci(d, seed=bs)) for bs in range(20)}
                if len(marks) > 1:
                    changed.append((name, task, did, sorted(marks)))
    print('HE1 / HE2 cells whose mark changes over bootstrap seeds 0-19:', changed if changed else 'none')
    for task in TASKS:
        did, arm, v = he4_pick(Dd, task, TUNE)
        d = []
        for s in FINAL:
            if Dd.ok('sgd', task, did, s) and Dd.ok('sgd', task, 'wd0', s):
                d.append(100 * (Dd.acc('sgd', task, did, s, arm) - Dd.acc('sgd', task, 'wd0', s, 'seed')))
        cis = [C.paired_ci(d, seed=bs) for bs in range(20)]
        cnt = {}
        for ci in cis:
            cnt[A.mark(ci)] = cnt.get(A.mark(ci), 0) + 1
        print(f'HE4 {task}: pick ({did}, {arm}); marks over 20 bootstrap seeds {cnt}; CI upper '
              f'{min(c["hi"] for c in cis):.2f}..{max(c["hi"] for c in cis):.2f}')
        for drop in TUNE:
            dd, aa, vv = he4_pick(Dd, task, [s for s in TUNE if s != drop])
            print(f'   without tuning seed {drop}: pick ({dd}, {aa}) val {vv:.4f}')
    for task in TASKS:
        d = []
        for s in FINAL:
            x = 100 * (Dd.acc('sgd', task, 'wd0', s, 'seed') - Dd.acc('sgd', task, 'wd0', s, 'kfac-W'))
            y = 100 * (Dd.acc('adamw', task, 'aT1', s, 'seed') - Dd.acc('adamw', task, 'aT1', s, 'kfac-W'))
            d.append(x - y)
        cnt = {}
        for bs in range(20):
            m = A.mark(C.paired_ci(d, seed=bs))
            cnt[m] = cnt.get(m, 0) + 1
        print(f'HE5 {task}: marks over 20 bootstrap seeds {cnt}')


# ----------------------------------------------------------------------------- R6 (N2)

def load_edge():
    rows = C.read_jsonl('e8a_r1_adamedge')
    net, comp, err = {}, {}, []
    for r in rows:
        if r['kind'] == 'net':
            if 'error' in r:
                err.append(r)
                continue
            k = (r['task'], r['decay_id'], r['lr'], r['seed'])
            assert k not in net, k
            net[k] = r
        else:
            k2 = r['rho'] if r['protocol'] == 'values' else r['beta']
            k = (r['task'], r['decay_id'], r['lr'], r['seed'], r['protocol'], r['arm'], k2)
            assert k not in comp, k
            comp[k] = r
    return rows, net, comp, err


def r6(Dd):
    section('R6 (N2, exploratory, not pre-registered): AdamW one lr step past the SPEC grid '
            '(results/e8a_r1_adamedge.jsonl)')
    rows, net, comp, err = load_edge()
    print(f'rows {len(rows)}, nets {len(net)}, compression rows {len(comp)}, errors {len(err)}, '
          f'diverged {sum(n["diverged"] for n in net.values())}; code identities {sorted({r["code"] for r in rows})}')
    tune_rows = [r for r in rows if r.get('split') == 'tune']
    print(f'tuning-seed rows: {len(tune_rows)}; rows with a test field: '
          f'{sum(any(k.startswith("test") and k != "test_removed" for k in r) for r in tune_rows)} '
          f'(all carry test_removed: {all(r.get("test_removed") for r in tune_rows)})')
    tcol = [k for k, n in net.items() if k[3] in TUNE and n['val'] < CHANCE[k[0]] + 0.10]
    print(f'tuning-seed nets collapsed on val: {len(tcol)}; compression rows over budget: '
          f'{sum(r["leftover"] < 0 for r in comp.values())} (min leftover {min(r["leftover"] for r in comp.values())})')
    picked = {t: Dd.lr_of('adamw', t) for t in TASKS}
    tuneval = {}
    for r in C.read_jsonl('e8a_adamtune'):
        if r['kind'] == 'net':
            tuneval.setdefault((r['task'], r['lr']), []).append(r['val'])
    for task in TASKS:
        lrs = sorted({k[2] for k in net if k[0] == task})
        for lr in lrs:
            v = [net[(task, 'aT1', lr, s)]['val'] for s in TUNE]
            pv = tuneval[(task, picked[task])]
            print(f'{task}: lambda 0, tuning-seed mean dense val at lr {lr:g}: {np.mean(v):.4f} (n={len(v)}) vs '
                  f'picked lr {picked[task]:g}: {np.mean(pv):.4f} -> {"edge lr higher" if np.mean(v) > np.mean(pv) else "picked lr stays"}')
    edge = {t: lr for (t, d, lr, s) in net if s in FINAL}
    for task, lr in sorted(edge.items()):
        print(f'\n{task}, AdamW lr {lr:g} (final seeds; SPEC-grid pick {picked[task]:g} in brackets)')
        cells = sorted({(d, net[(task, d, lr, 0)]['lam'], net[(task, d, lr, 0)]['a_T']) for (t, d, l, s) in net
                        if t == task and l == lr}, key=lambda x: -x[2])

        def acc(did, s, arm, prot='values', k=0.1):
            return comp[(task, did, lr, s, prot, arm, k)]['test']

        for did, lam, aT in cells:
            ok = [s for s in FINAL if not net[(task, did, lr, s)]['diverged']]
            dense = np.mean([net[(task, did, lr, s)]['test'] for s in ok])
            old = np.mean(Dd.dense('adamw', task, did))
            col = [s for s in ok if net[(task, did, lr, s)]['test'] < CHANCE[task] + 0.10]
            out = []
            for a, b, prot, k in (('seedA', 'kfac-W', 'values', 0.1), ('seedA', 'seed', 'values', 0.1),
                                  ('seed', 'kfac-W', 'values', 0.1), ('seedA', 'kfac-W', 'bytes_int8', 0.05)):
                ci = C.paired_ci([100 * (acc(did, s, a, prot, k) - acc(did, s, b, prot, k)) for s in ok])
                out.append(f'{a}-{b} {prot} {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] {ci["wins"]}/{ci["n"]} '
                           f'{A.mark(ci)}')
            print(f'  {did} lam {lam:g} a_T {aT:.3g}: nets {len(ok)}, collapsed {len(col)}, dense test {dense:.3f} '
                  f'({old:.3f}); ' + '; '.join(out))
        # HE5 at the edge lr, paired by seed with SGD lambda 0
        d, aa = [], []
        for s in FINAL:
            x = 100 * (Dd.acc('sgd', task, 'wd0', s, 'seed') - Dd.acc('sgd', task, 'wd0', s, 'kfac-W'))
            y = 100 * (acc('aT1', s, 'seed') - acc('aT1', s, 'kfac-W'))
            d.append(x - y)
            aa.append(y)
        ci = C.paired_ci(d)
        print(f'  HE5 quantity at lr {lr:g}: Adv_Adam {np.mean(aa):+.1f}; Adv_SGD - Adv_Adam {A.fmt(ci)} {A.mark(ci)}')
    # cross-check with the reviewer's independent implementation
    rv = [json.loads(l) for l in open(os.path.join(VERIFY, 'adam_edge.jsonl')) if l.strip()]
    eq_t = eq_v = n_t = n_v = 0
    for r in rv:
        k = (r['task'], 'aT1', r['lr'], r['seed'])
        if r['stage'] == 'tune':
            n_v += 1
            eq_v += k in net and net[k]['val'] == r['val']
        else:
            n_t += 1
            mine_adv = 100 * (comp[(*k, 'values', 'seed', 0.1)]['test'] - comp[(*k, 'values', 'kfac-W', 0.1)]['test'])
            eq_t += k in net and net[k]['test'] == r['dense_test'] and abs(mine_adv - r['adv_adam']) < 1e-9
    print(f'\ncross-check with verify/E8a_r1/adam_edge.jsonl (reviewer, own code): tuning val equal {eq_v}/{n_v}; '
          f'final dense test and Adv_Adam equal {eq_t}/{n_t}')


# ----------------------------------------------------------------------------- R7 (N3)

def r7(Dd):
    section('R7 (N3, exploratory): projection of W on W_0, K-FAC vs plain metric, own start vs placebo start '
            '(results/e8a_r1_proj.jsonl); hidden layers 0-4, final seeds 0-9, SGD')
    rows = [r for r in C.read_jsonl('e8a_r1_proj') if r['kind'] == 'proj']
    err = [r for r in rows if 'error' in r]
    ok = [r for r in rows if 'error' not in r]
    print(f'rows {len(rows)}, errors {len(err)}; code identities {sorted({r["code"] for r in rows})}')
    print(f'equal to the E8a records: dense test {sum(r["equal_test"] for r in ok)}/{len(ok)}, dense val '
          f'{sum(r["equal_val"] for r in ok)}/{len(ok)}, c_l (all 6 layers, fp32) {sum(r["equal_c"] for r in ok)}/{len(ok)}')
    rv = {(r['task'], r['did']): r for r in (json.loads(l) for l in open(os.path.join(VERIFY, 'probes.jsonl')))
          if r['probe'] == 'c_placebo'}
    print('| task | decay | a_T | median c_kfac | median c_plain | median c_kfac placebo | median abs(c_kfac placebo) | '
          'median c_plain placebo | c_kfac, c_plain = reviewer |')
    print('|---|---|---|---|---|---|---|---|---|')
    n_eq = n_cells = 0
    max_plc_dev = 0.0
    plc_range, plc_abs = [], []
    for task in TASKS:
        for did, lam, aT, lr in Dd.cells[('sgd', task)]:
            sel = [r for r in ok if r['task'] == task and r['decay_id'] == did]
            if not sel:
                continue
            g = {k: [r[k][l] for r in sel for l in HIDDEN] for k in ('c_kfac', 'c_plain', 'c_kfac_plc', 'c_plain_plc')}
            med = {k: float(np.median(v)) for k, v in g.items()}
            mabs = float(np.median(np.abs(g['c_kfac_plc'])))
            r = rv.get((task, did))
            same = r is not None and med['c_kfac'] == r['c'] and med['c_plain'] == r['c_plain']
            plc_dev = max(abs(med['c_kfac_plc'] - r['c_placebo']), abs(mabs - r['c_placebo_abs']))
            max_plc_dev = max(max_plc_dev, plc_dev)
            n_eq += same
            n_cells += 1
            if not (task == 'global' and did == 'wd0.03'):
                plc_range.append(med['c_kfac_plc'])
                plc_abs.append(mabs)
            print(f'| {task} | {did} | {A.aT_str(aT)} | {med["c_kfac"]:.3f} | {med["c_plain"]:.3f} | '
                  f'{med["c_kfac_plc"]:+.3f} | {mabs:.3f} | {med["c_plain_plc"]:+.4f} | {"yes" if same else "no"} |')
    print(f'cells whose median c_kfac and c_plain equal the reviewer\'s exactly: {n_eq}/{n_cells}; placebo medians '
          f'(signed and abs) differ from the reviewer\'s by at most {max_plc_dev:.1e} (my placebo c is rounded to fp32 '
          f'like c_l)')
    print(f'median K-FAC placebo c over the 26 non-degenerate cells: {min(plc_range):+.3f} to {max(plc_range):+.3f}; '
          f'median abs(placebo c): {min(plc_abs):.3f} to {max(plc_abs):.3f}')
    exc = []
    for r in ok:
        for l in HIDDEN:
            exc.append(r['c_plain'][l] - r['a_T'])
    print(f'plain metric, c_plain - a_T over all nets and hidden layers: median {np.median(exc):+.3f}, '
          f'q25 {np.quantile(exc, 0.25):+.3f}, q75 {np.quantile(exc, 0.75):+.3f}')
    for task in TASKS:
        e = [r['c_plain'][l] - r['a_T'] for r in ok if r['task'] == task
             and not (task == 'global' and r['decay_id'] == 'wd0.03') for l in HIDDEN]
        print(f'   {task}: median c_plain - a_T {np.median(e):+.3f}')
    # HE3 under other hidden-layer sets, from the E8a records
    for name, layers in (('layers 0-4 (as RESULT)', [0, 1, 2, 3, 4]), ('layers 1-4', [1, 2, 3, 4]),
                         ('all 6 layers', [0, 1, 2, 3, 4, 5])):
        n_ok = n = 0
        for task in TASKS:
            for did, lam, aT, lr in Dd.cells[('sgd', task)]:
                dev = [abs(Dd.get_net('sgd', task, did, s)['c'][l] - Dd.get_net('sgd', task, did, s)['a_T'])
                       for s in FINAL if Dd.ok('sgd', task, did, s) for l in layers]
                n += 1
                n_ok += float(np.median(dev)) <= 0.1
        print(f'HE3 with {name}: cells with median |c_l - a_T| <= 0.1: {n_ok}/{n}')


# ----------------------------------------------------------------------------- R8 (N5)

def r8():
    section('R8 (N5): the reviewer\'s int8 seed-byte probe (verify/E8a_r1/probes.jsonl, read only; not rerun by me)')
    rv = [json.loads(l) for l in open(os.path.join(VERIFY, 'probes.jsonl'))]
    sel = [r for r in rv if r['probe'] == 'int8_seed_bytes']
    same0 = sum(r['ranks']['seedA_0bytes'] == r['ranks']['kfac-W'] for r in sel)
    same8 = sum(r['ranks']['seedA_8bytes'] == r['ranks']['kfac-W'] for r in sel)
    print(f'digits10 decays 1e-2 and 3e-2, final seeds: seedA with 0 seed bytes has kfac-W\'s ranks in {same0}/{len(sel)}'
          f' nets; with 8 seed bytes in {same8}/{len(sel)}')


def r9():
    section('R9: costs of the two exploratory repair runs (1 thread)')
    for name in ('e8a_r1_adamedge', 'e8a_r1_proj'):
        rows = C.read_jsonl(name)
        nets = [r for r in rows if r['kind'] in ('net', 'proj') and 'error' not in r]
        steps = sum(r['steps'] for r in nets)
        cpu = sum(r.get('total_s', 0) for r in nets)
        ts = sorted(r['t'] for r in rows)
        print(f'{name}: nets {len(nets)} ({sum(r.get("split") == "tune" for r in nets)} tuning-seed), optimiser steps '
              f'{steps}, train+measure CPU time {cpu / 60:.1f} min; rows written {ts[0]} .. {ts[-1]}')


def main(argc: int, *argv: str) -> int:
    Dd = A.Data()
    section('Files and identities')
    print('E8a run files:', [os.path.basename(p) for p in Dd.files], 'nets', len(Dd.net), 'comp rows', len(Dd.comp))
    print('analysis identity (this file):', C.code_identity(os.path.abspath(__file__)))
    print('analysis identity (e8a_analyze.py, imported):', C.code_identity(os.path.join(ROOT, 'code', 'e8a_analyze.py')))
    print('run identity (e8a_run.py and its imports):', C.code_identity(*__import__('e8a_run').CODE_PATHS))
    r1(Dd)
    r2(Dd)
    r3(Dd)
    r4()
    r5(Dd)
    r6(Dd)
    r7(Dd)
    r8()
    r9()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
