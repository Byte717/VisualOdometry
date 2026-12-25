"""E8c repair after review round 1 (verify/E8c_r1/REVIEW.md): every number of RESULT_E8c.md.

Part A runs the unchanged base analysis (e8c_analyze.main, without --fig). It prints every number of the RESULT as
it stood before the repair. Part B prints, from the same JSONL, the numbers the repair corrects or adds:
  B1  c_TF (8 draws) against c_EF, net by net: how many nets have them equal, how many differ (section 4.5).
  N1  c_plain(W0) - a_T without intermediate rounding (section 3, descriptive bullet); the median metric-norm ratio
      over all null draws (section 4.4).
  N2  the exploratory curve: c_plain(W0) against a_t (section 4.6).
  N3  exploratory, post hoc (suggested by the reviewer): each null W0'(k) rescaled to W0's metric norm.
      c(aV) = c(V) / a, so with a = |W0|_M / |W0'(k)|_M the rescaled null is
          c_matched(k) = c(W0'(k)) * sqrt(den(W0'(k)) / den(W0)),
      where den(V) = |V|_M^2 is the denominator of c. Comparing c(W0) with c_matched(k) is the same as comparing
      the metric cosines cos_M(W, W0) and cos_M(W, W0'(k)).
  N4  c(W0) tested against 0, beside c(W0) - mean_k c(W0'(k)) (the null is centred on 0 by symmetry).
No new runs and no records are written. Statistics and marks as in e8c_analyze.py: per net, the mean over hidden
layers 1-4; common.paired_ci over one list of per-seed values; REAL mean >= 0.5 and CI lower > 0, ARTIFACT CI
upper < 0.2, UNCLEAR otherwise. Non-collapsed nets only (the primary reading).

Run from code/: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e8c_r1_analyze.py [--no-base]
--no-base skips part A.
"""
import os
from collections import defaultdict

import numpy as np

import common as C
import e8c_analyze as A

TASKS, DECAYS, HIDDEN, SEEDS = A.TASKS, A.DECAYS, A.HIDDEN, A.SEEDS


def noncollapsed(nets, t, d):
    return [s for s in SEEDS if (t, d, s) in nets and not nets[(t, d, s)]['collapsed']]


def part_b1(nets, cs):
    print('\n== R1/B1: c_TF (8 draws) against c_EF, net by net (non-collapsed nets; 6 layers x 2 references = 12 '
          'values per net)')
    print('   "equal" = relative difference <= tol (the base analysis uses tol 1e-12 and counts nets equal in all 12)')
    for t in TASKS:
        for d in DECAYS:
            sel = noncollapsed(nets, t, d)
            if not sel:
                continue
            out = []
            for tol in (1e-12, 1e-6):
                all_eq, none_eq = 0, 0
                for s in sel:
                    n_eq = 0
                    for l in range(6):
                        for ref in ('W0', 'W0null'):
                            a = cs[(t, d, s, l, 'tf', ref, None, 'final')]['value']
                            b = cs[(t, d, s, l, 'ef', ref, None, 'final')]['value']
                            if a is not None and b is not None and abs(a - b) <= tol * max(abs(b), 1e-300):
                                n_eq += 1
                    all_eq += n_eq == 12
                    none_eq += n_eq == 0
                out.append(f'tol {tol:g}: equal in all 12 values {all_eq}/{len(sel)}, differ in at least one '
                           f'{len(sel) - all_eq}/{len(sel)}, equal in none {none_eq}/{len(sel)}')
            dif = []
            for s in sel:
                v = A.per_net(cs, t, d, s, 'tf', None, 'final')
                w = A.per_net(cs, t, d, s, 'ef', None, 'final')
                if v is not None and w is not None:
                    dif.append(abs(v[0] - w[0]))
            print(f'  {t} {d}: ' + ' | '.join(out) + f' | median over nets of |c_TF(W0) - c_EF(W0)| (layers 1-4 '
                  f'mean) {np.median(dif):.4f}')


def part_n1(nets, cs, null_rows):
    print('\n== R1/N1a: c_plain(W0) - a_T, mean over non-collapsed nets of the layers 1-4 mean (no intermediate '
          'rounding)')
    for t in TASKS:
        parts = []
        for d in DECAYS:
            ci, nu, a, b = A.cell(nets, cs, t, d, 'plain', None, None)
            if ci is None:
                parts.append(f'{d}: undefined')
                continue
            aT = nets[(t, d, 0)]['a_T']
            parts.append(f'{d}: c_plain {a:.5f} - a_T {aT:.4g} = {a - aT:+.5f} (3 decimals {a - aT:+.3f})')
        print(f'  {t}: ' + ' | '.join(parts))
    print('\n== R1/N1b: |W0|_M^2 / |W0\'(k)|_M^2 (K-FAC 0.01 traj30), hidden layers, non-collapsed nets, all 40 k: '
          'median [5%, 95%], 4 decimals')
    nn = {(r['task'], r['decay_id'], r['seed']): r for r in null_rows if r['kind'] == 'net' and 'error' not in r}
    cn = {(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['delta'], r['window']): r
          for r in null_rows if r['kind'] == 'cnull'}
    for t in ('planted',):
        for d in ('wd0.03',):
            rr = []
            for s in noncollapsed(nn, t, d):
                for l in HIDDEN:
                    r = cn[(t, d, s, l, 'kfac', 0.01, 'traj30')]
                    rr += [r['den_W0'] / x for x in r['null_dens'] if x > 0]
            print(f'  {t} {d}: median {np.median(rr):.4f} [5%: {np.quantile(rr, 0.05):.4f}, 95%: '
                  f'{np.quantile(rr, 0.95):.4f}], n {len(rr)}')


def part_n2():
    print('\n== R1/N2: exploratory curve (digits10, decay 3e-2, seeds 0-2): c_plain(W0) against a_t, mean over seeds '
          'and layers 1-4')
    cr = [r for r in C.read_jsonl('e8c_curve') if r['kind'] == 'curve' and r['hidden'] and r['reference'] == 'W0']
    rows = []
    for stp in sorted({r['step'] for r in cr}):
        sel = [r for r in cr if r['step'] == stp]
        cp = float(np.mean([r['c_plain'] for r in sel]))
        rows.append((sel[0]['frac'], sel[0]['a_t'], cp))
        print(f"  frac {sel[0]['frac']:.1f}: a_t {sel[0]['a_t']:.3g}  c_plain(W0) {cp:.4f}  c_plain - a_t "
              f"{cp - sel[0]['a_t']:+.4f}")
    late = [cp for f, at, cp in rows if f >= 0.2 - 1e-9]
    print(f'  from 20% on: c_plain(W0) between {min(late):.4f} and {max(late):.4f}; a_t at 100% {rows[-1][1]:.3g}')


def null_arrays(null_rows):
    nn = {(r['task'], r['decay_id'], r['seed']): r for r in null_rows if r['kind'] == 'net' and 'error' not in r}
    cn = {(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['delta'], r['window']): r
          for r in null_rows if r['kind'] == 'cnull'}

    def get(t, d, met, dl, w):
        """Per non-collapsed net: c(W0) layer mean, raw null layer means over k, matched null layer means over k."""
        cw, raw, mat, seeds = [], [], [], []
        for s in noncollapsed(nn, t, d):
            a, b, c = [], [], []
            ok = True
            for l in HIDDEN:
                r = cn.get((t, d, s, l, met, dl, w))
                if (r is None or r['value_W0'] is None or r['den_W0'] is None or not r['den_W0'] > 0
                        or any(v is None for v in r['null_values']) or any(not (x > 0) for x in r['null_dens'])):
                    ok = False
                    break
                nv = np.array(r['null_values'], dtype=float)
                nd = np.array(r['null_dens'], dtype=float)
                a.append(r['value_W0'])
                b.append(nv)
                c.append(nv * np.sqrt(nd / r['den_W0']))
            if ok:
                cw.append(float(np.mean(a)))
                raw.append(np.mean(np.array(b), 0))
                mat.append(np.mean(np.array(c), 0))
                seeds.append(s)
        if not cw:
            return None
        return np.array(cw), np.array(raw), np.array(mat), seeds
    return nn, get


def part_n3_n4(null_rows):
    nn, get = null_arrays(null_rows)
    specs = [('kfac', 0.01, 'traj30', 'HE12 c_KFAC traj30 0.01'), ('tf', None, 'final', 'HE14 c_TF'),
             ('ef', None, 'final', 'HE14 c_EF')]
    print('\n== R1/N3 (exploratory, post hoc, reviewer\'s suggestion): null rescaled to W0\'s metric norm, '
          'c_matched(k) = c(W0\'(k)) sqrt(den(W0\'(k)) / den(W0)); 40 nulls per net; non-collapsed nets')
    print('   columns: n nets | c(W0) mean | within-net sd of the null over k, median over nets: raw -> matched | '
          'z = (c(W0) - mean_k) / sd_k, median [min]: raw -> matched | share of (net, k) matched nulls >= c(W0) '
          '(count) | smallest per-net margin c(W0) - max_k matched | marks over 40 matched draws R/U/A | mark with '
          'k = 0 matched | c(W0) - mean_k matched')
    for met, dl, w, lab in specs:
        print(f'  {lab}')
        for t in TASKS:
            for d in DECAYS:
                g = get(t, d, met, dl, w)
                if g is None:
                    continue
                cw, raw, mat, seeds = g
                sd_r, sd_m = raw.std(1, ddof=1), mat.std(1, ddof=1)
                z_r = (cw - raw.mean(1)) / sd_r
                z_m = (cw - mat.mean(1)) / sd_m
                ge = int((mat >= cw[:, None]).sum())
                marg = float((cw - mat.max(1)).min())
                marks = defaultdict(int)
                for k in range(mat.shape[1]):
                    marks[A.mark(C.paired_ci(list(cw - mat[:, k])))] += 1
                m0 = A.mark(C.paired_ci(list(cw - mat[:, 0])))
                ci_m = C.paired_ci(list(cw - mat.mean(1)))
                print(f'    {t:8s} {d:7s} n {len(cw):2d} | {cw.mean():+.3f} | sd {np.median(sd_r):.3f} -> '
                      f'{np.median(sd_m):.3f} | z {np.median(z_r):.1f} [{z_r.min():.1f}] -> {np.median(z_m):.1f} '
                      f'[{z_m.min():.1f}] | >= {ge / mat.size:.3f} ({ge}/{mat.size}) | margin {marg:+.3f} | '
                      f'{marks["REAL"]}/{marks["UNCLEAR"]}/{marks["ARTIFACT"]} | k=0 {m0} | {A.fmt(ci_m)}')
    # HE13 under each matched draw: all six delta > 0 cells REAL with the same k
    print('  HE13 under each matched null draw (decay 3e-2; same k in all six delta > 0 cells): draws with all six '
          'REAL')
    cells = [(w, dl) for w in ('traj30', 'final') for dl in (1e-3, 1e-2, 1e-1)]
    for t in ('digits10', 'planted'):
        arr = {c: get(t, 'wd0.03', 'kfac', c[1], c[0]) for c in cells}
        K = arr[cells[0]][2].shape[1]
        ok = sum(all(A.mark(C.paired_ci(list(arr[c][0] - arr[c][2][:, k]))) == 'REAL' for c in cells)
                 for k in range(K))
        print(f'    {t}: {ok}/{K}')
    print('\n== R1/N4: c(W0) against 0 and against the mean of the 40 raw nulls, HE12 metric (K-FAC 0.01 traj30), '
          'non-collapsed nets')
    for t in TASKS:
        for d in DECAYS:
            g = get(t, d, 'kfac', 0.01, 'traj30')
            if g is None:
                continue
            cw, raw, mat, seeds = g
            print(f'  {t:8s} {d:7s}: c(W0) - 0 {A.fmt(C.paired_ci(list(cw)))} | c(W0) - mean_k raw null '
                  f'{A.fmt(C.paired_ci(list(cw - raw.mean(1))))} | grand mean of the raw null {raw.mean():+.3f}')


def main(argc: int, *argv: str) -> int:
    print('E8c repair analysis (round 1); code identity', C.code_identity(os.path.abspath(__file__)),
          '| base analysis identity', C.code_identity(os.path.abspath(A.__file__)))
    if '--no-base' not in argv:
        print('\n######## Part A: unchanged base analysis (e8c_analyze.main, no figure)\n')
        rc = A.main(1, 'e8c_analyze.py')
        print(f'\n######## Part A exit {rc}')
    print('\n######## Part B: repair after review round 1')
    nets, cs, codes, n_rows, code_err, undefined = A.load()
    null_rows = C.read_jsonl('e8c_nulls_a') + C.read_jsonl('e8c_nulls_b')
    print('rows', n_rows, 'nets', len(nets), 'code errors', len(code_err), 'undefined metric rows', len(undefined),
          '| null-family rows', len(null_rows), 'codes', sorted({r['code'] for r in null_rows}))
    part_b1(nets, cs)
    part_n1(nets, cs, null_rows)
    part_n2()
    part_n3_n4(null_rows)
    print('\nE8c repair analysis done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
