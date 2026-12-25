"""E5 v2 summary tables that span several result files (no training; reads JSONL only).

  1. determinism: arms that do not use usefulness must give bit-identical v1 and v2 rows
  2. v2 minus v1 per arm (same seeds): how much the repair changed each usefulness-driven arm
  3. layer ranking by usefulness in the first window (chord and path estimators)
  4. E5b parameter-count confound: params per arm, and the seed-level link between params and accuracy
  5. E5c compute and accuracy: every freezing / stopping arm in gross, net and full-cost units
  6. completeness: per-window measured guide-loss change vs the sum over layers of U

Usage: e5_v2_summary.py
"""
import numpy as np

import common as C
import e5_explore as X
import e5_training as E

V1_MAIN = 'a21eaa02d927729d'
V1_EXPL = '64b5595d8287ad4f'


def table(rows, kind='final'):
    T = {}
    for r in rows:
        if r.get('kind') == kind:
            T.setdefault(r['task'], {}).setdefault(r['arm'], {})[r['seed']] = r
    return T


def ci_str(a, b, key='test_acc', seeds=None):
    seeds = sorted(set(a) & set(b)) if seeds is None else seeds
    c = C.paired_ci([100 * (a[s][key] - b[s][key]) for s in seeds])
    return c, f'{c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] {c["wins"]}/{c["losses"]}'


def main(argc: int, *argv: str) -> int:
    v2m_code = C.code_identity(*E.CODE_PATHS)
    v2x_code = C.code_identity(*X.CODE_PATHS)
    v2m = table([r for r in C.read_jsonl(E.NAME) if r.get('code') == v2m_code])
    v1m = table([r for r in C.read_jsonl(E.NAME + '_superseded_v1') if r.get('code') == V1_MAIN])
    try:
        v2x = table([r for r in C.read_jsonl(X.NAME) if r.get('code') == v2x_code])
    except FileNotFoundError:
        v2x = {}
    v1x = table([r for r in C.read_jsonl(X.NAME + '_superseded_v1') if r.get('code') == V1_EXPL])
    print(f'v2 main identity {v2m_code}; v2 explore identity {v2x_code}; v1 main {V1_MAIN}; v1 explore {V1_EXPL}')
    seeds = list(range(10))
    for task in ('digits10', 'planted'):
        M, M1 = v2m.get(task, {}), v1m.get(task, {})
        XX, X1 = v2x.get(task, {}), v1x.get(task, {})
        if not M:
            continue
        print(f'\n################ {task}')
        # 1. determinism
        print('\n1. determinism (arms without usefulness): v2 test acc == v1 test acc, seeds 0-9')
        for arm in ('plain_tmg', 'plain_full', 'gate', 'scale', 'randgate', 'realloc_rand'):
            if arm in M and arm in M1:
                same = sum(M[arm][s]['test_acc'] == M1[arm][s]['test_acc'] and M[arm][s]['lr'] == M1[arm][s]['lr']
                           for s in seeds)
                print(f'   {arm}: identical in {same}/10 seeds')
        for arm in ('plain_tmg', 'plain_full', 'gate', 'scale', 'randgate', 'small_fixed'):
            if arm in XX and arm in X1:
                ss = sorted(set(XX[arm]) & set(X1[arm]))
                same = sum(XX[arm][s]['test_acc'] == X1[arm][s]['test_acc'] for s in ss)
                print(f'   explore {arm}: identical in {same}/{len(ss)} seeds')
        # 2. v2 - v1
        print('\n2. v2 minus v1, test acc, points (same seeds; v1 = trapezoid U and degenerate bottom-up schedule)')
        for arm in ('realloc', 'realloc_inv', 'freeze', 'freeze_fixed'):
            if arm in M and arm in M1:
                _, s = ci_str(M[arm], M1[arm], seeds=seeds)
                print(f'   {arm}: v2 {100 * np.mean([M[arm][x]["test_acc"] for x in seeds]):.2f} v1 '
                      f'{100 * np.mean([M1[arm][x]["test_acc"] for x in seeds]):.2f}; v2 - v1 {s}; LR v2 {M[arm][0]["lr"]} '
                      f'v1 {M1[arm][0]["lr"]}')
        for arm in ('stop_equal', 'freeze0', 'prune_low', 'prune_high', 'prune_rand'):
            if arm in XX and arm in X1:
                _, s = ci_str(XX[arm], X1[arm], seeds=seeds)
                print(f'   explore {arm}: v2 - v1 {s}')
        # 3. ranking
        print('\n3. which hidden layer has the highest / lowest usefulness in the first window (seeds 0-9)')
        for arm, w in (('realloc', '0-300'), ('realloc_path', '0-300'), ('freeze', '0-100'), ('freeze_path', '0-100')):
            if arm not in M:
                continue
            first = np.array([M[arm][s]['usefulness_hist'][0][:4] for s in seeds])
            print(f'   {arm} window {w}: argmax counts per layer {np.bincount(first.argmax(1), minlength=4).tolist()}, '
                  f'argmin counts {np.bincount(first.argmin(1), minlength=4).tolist()}; mean U {np.round(first.mean(0), 3).tolist()}')
        for arm in ('realloc', 'realloc_path'):
            if arm in M:
                h = np.array([M[arm][s]['usefulness_hist'] for s in seeds])  # seeds x moves x 4
                late = h[:, 5:, :].sum(1)
                print(f'   {arm} windows 1500-2700 (summed): argmax counts {np.bincount(late.argmax(1), minlength=4).tolist()}, '
                      f'argmin counts {np.bincount(late.argmin(1), minlength=4).tolist()}')
        # path vs chord decision agreement on the shared trajectory (first move, first freeze check)
        if 'realloc_path' in M and 'realloc' in M:
            same = sum(M['realloc'][s]['moves'][0]['src'] == M['realloc_path'][s]['moves'][0]['src'] and
                       M['realloc'][s]['moves'][0]['dst'] == M['realloc_path'][s]['moves'][0]['dst'] for s in seeds)
            print(f'   first move (step 300, same trajectory): chord and path agree in {same}/10 seeds')
        if 'freeze_path' in M and 'freeze' in M:
            same = sum([f == 200 for f in M['freeze'][s]['frozen_at']] == [f == 200 for f in M['freeze_path'][s]['frozen_at']]
                       for s in seeds)
            print(f'   first freeze check (step 200, same trajectory): chord and path freeze the same layers in {same}/10 seeds')
        if 'realloc' in M1 and 'realloc' in M:
            same = sum(M['realloc'][s]['moves'][0]['src'] == M1['realloc'][s]['moves'][0]['src'] and
                       M['realloc'][s]['moves'][0]['dst'] == M1['realloc'][s]['moves'][0]['dst'] for s in seeds)
            print(f'   first move: v2 chord and v1 trapezoid agree in {same}/10 seeds')
        if 'freeze' in M1 and 'freeze' in M:
            same = sum([f == 200 for f in M['freeze'][s]['frozen_at']] == [f == 200 for f in M1['freeze'][s]['frozen_at']]
                       for s in seeds)
            print(f'   first freeze check: v2 chord and v1 trapezoid freeze the same layers in {same}/10 seeds')
        # 4. params confound
        print('\n4. E5b parameter counts and the link between parameter difference and accuracy difference')
        for a, b in (('realloc', 'realloc_inv'), ('realloc_path', 'realloc_inv_path'), ('realloc', 'plain_tmg'),
                     ('realloc_inv', 'plain_tmg')):
            if a in M and b in M:
                dp = np.array([M[a][s]['params'] - M[b][s]['params'] for s in seeds])
                da = np.array([100 * (M[a][s]['test_acc'] - M[b][s]['test_acc']) for s in seeds])
                rho = C.spearman(dp, da) if np.std(dp) > 0 else float('nan')
                print(f'   {a} - {b}: params {np.mean([M[a][s]["params"] for s in seeds]):.0f} vs '
                      f'{np.mean([M[b][s]["params"] for s in seeds]):.0f} (diff mean {dp.mean():+.0f}, '
                      f'{100 * dp.mean() / np.mean([M[b][s]["params"] for s in seeds]):+.1f}%); Spearman(param diff, acc diff) '
                      f'over seeds {rho:+.2f}')
        if 'small_fixed' in XX:
            _, s = ci_str(XX['small_fixed'], M['plain_tmg'], seeds=seeds)
            print(f'   reference: small_fixed 4x[39] ({np.mean([XX["small_fixed"][x]["params"] for x in seeds]):.0f} params) '
                  f'minus plain_tmg 4x[48]: {s}')
        # 5. E5c compute
        print('\n5. E5c: freezing / stopping arms (seeds 0-9). Savings relative to plain training on train-minus-guide')
        print('| arm | LR | schedule / rule | SGD steps run | saving, weight-grad units | net of usefulness work | '
              'full backward saving | total (fwd+bwd) saving | total, net | test % | vs plain_tmg | compute mark '
              '(gross / net / total-net) |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|')
        arms = [(a, M) for a in ('freeze', 'freeze_path', 'freeze_fixed', 'freeze_td') if a in M] + \
               [(a, XX) for a in ('stop_equal', 'freeze0') if a in XX]
        for arm, src in arms:
            rs = [src[arm][s] for s in seeds]
            steps_run = np.mean([r['steps_run'] for r in rs])
            if arm == 'stop_equal':
                T = M['plain_tmg'][0]['steps']
                gross = 1 - rs[0]['steps'] / T
                net, bwd, tot, totnet = gross, gross, gross, gross
                rule = f'all layers stop at step {rs[0]["steps"]}'
            else:
                gross = np.mean([r['saving'] for r in rs])
                net = np.mean([r['saving'] - r['guide_cost_rel'] for r in rs])
                bwd = np.mean([r['saving_bwd_full'] for r in rs])
                tot = np.mean([r['saving_total'] for r in rs])
                totnet = np.mean([r['saving_total'] - r['guide_total_rel'] for r in rs])
                rule = str(rs[0]['sched']) if rs[0].get('sched') else 'usefulness < 10% of peak' + \
                    (' (threshold 0)' if arm == 'freeze0' else '')
            c, s = ci_str(src[arm], M['plain_tmg'], seeds=seeds)
            marks = ' / '.join(E.verdict_compute(v, c) for v in (gross, net, totnet))
            print(f'| {arm} | {rs[0]["lr"]} | {rule} | {steps_run:.0f} | {gross:.3f} | {net:.3f} | {bwd:.3f} | {tot:.3f} | '
                  f'{totnet:.3f} | {100 * np.mean([r["test_acc"] for r in rs]):.2f} | {s} | {marks} |')
        print('\n   paired comparisons between E5c arms (test acc, points):')
        pairs = [('freeze', 'freeze_fixed', M, M), ('freeze', 'freeze_td', M, M), ('freeze_td', 'freeze_fixed', M, M),
                 ('freeze_path', 'freeze', M, M), ('freeze_path', 'freeze_td', M, M), ('freeze_path', 'freeze_fixed', M, M)]
        if 'stop_equal' in XX:
            pairs += [('freeze', 'stop_equal', M, XX), ('freeze_td', 'stop_equal', M, XX), ('freeze_fixed', 'stop_equal', M, XX)]
        for a, b, sa, sb in pairs:
            if a in sa and b in sb:
                c, s = ci_str(sa[a], sb[b], seeds=seeds)
                print(f'   {a} - {b}: {s} {E.verdict_gain(c)}')
        if 'freeze' in M:
            fa = np.array([M['freeze'][s]['frozen_at'] for s in seeds], dtype=float)
            print(f'   freeze frozen_at median {np.median(fa, 0).astype(int).tolist()}, min {fa.min(0).astype(int).tolist()}, '
                  f'max {fa.max(0).astype(int).tolist()}; order top-down (output layer not later than layer 0) in '
                  f'{int((fa[:, 4] <= fa[:, 0]).sum())}/10 seeds, strictly in {int((fa[:, 4] < fa[:, 0]).sum())}/10')
        # 6. completeness per window
        print('\n6. completeness per window: |sum_l U_l - measured guide-loss decrease|')
        for arm in ('freeze', 'freeze_path', 'realloc', 'realloc_path', 'realloc_inv', 'realloc_inv_path'):
            if arm not in M:
                continue
            key = 'usefulness_hist' if arm.startswith('freeze') else 'usefulness_hist_all'
            res, mag = [], []
            for s in seeds:
                r = M[arm][s]
                for u, dl in zip(r[key], r['dl_hist']):
                    res.append(abs(sum(u) - dl))
                    mag.append(abs(dl))
            print(f'   {arm}: windows {len(res)}, max residual {max(res):.2e}, mean {np.mean(res):.2e} '
                  f'(mean |measured change| {np.mean(mag):.3f})')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
