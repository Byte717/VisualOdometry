"""Reviewer T5 round 1: compare my reruns with the builder's code (rerun_main/extra/long.jsonl) to the builder's
rows, field by field (exact equality; only 't', 'code', 'elapsed_s' and 'net_file' are ignored).
Also summarises the unstacked reimplementation (indep.jsonl) against the builder's rows and the pass mark, and the
alternative-recipe runs (alt_recipe.jsonl), if present.
Usage (from verify/T5_r1/): compare_repro.py
"""
import math
from collections import Counter

import numpy as np

import vrec as V
from tcommon import C

IGN = {'t', 'code', 'elapsed_s', 'net_file'}
SEEDS = list(range(10))
THR = {'add': 62.15, 'lin': 87.10, 'mlp': 77.35}


def key(r):
    return (r['protocol'], r['variant'], r.get('input'), r['seed'], r['steps'], r.get('kind'), r.get('K'), r.get('T'))


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def compare(mine_name, builder_names):
    ref = {}
    for n in builder_names:
        for r in V.builder(n):
            ref[key(r)] = r
    mine = V.mine(mine_name)
    n_eq, n_rows, diffs = 0, 0, Counter()
    by_arm = Counter()
    for r in mine:
        k = key(r)
        n_rows += 1
        b = ref.get(k)
        if b is None:
            diffs['missing in builder'] += 1
            continue
        fields = (set(r) | set(b)) - IGN
        bad = [f for f in fields if not same(r.get(f), b.get(f))]
        if not bad:
            n_eq += 1
            by_arm[(r['protocol'], r['variant'], r.get('input'))] += 1
        else:
            for f in bad:
                diffs[f] += 1
    print(f'{mine_name}: {n_eq} of {n_rows} rows equal in every field; differing fields {dict(diffs)}')
    for k_, c in sorted(by_arm.items()):
        print(f'    {k_}: {c} rows equal')
    return n_eq, n_rows


def t4c():
    return {(r['variant'], r['seed']): r for r in V.builder('t4cd_extrap') if r.get('protocol') == 'final'}


def P_t4(r):
    return 100 * np.mean([r[f'test_K{K}'] for K in (4, 5, 6)])


def H_t4(r):
    return 100 * np.mean([r[f'test_K{K}_T{K + 2}'] - r[f'test_K{K}'] for K in (1, 2, 3)])


def builder_PH(scheme, v):
    acc = {}
    for r in V.builder(f't5_{scheme}'):
        if r['protocol'] == scheme and r['variant'] == v and r.get('kind') == 'eval':
            acc.setdefault(r['seed'], {})[(r['K'], r['T'])] = r['test_acc']
    P = {s: 100 * np.mean([acc[s][(K, K)] for K in (4, 5, 6)]) for s in acc}
    H = {s: 100 * np.mean([acc[s][(K, K + 2)] - acc[s][(K, K)] for K in (1, 2, 3)]) for s in acc}
    D = {s: 100 * np.mean([acc[s][(K, K)] for K in (1, 2, 3)]) for s in acc}
    return P, H, D


def fmt(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def indep_summary():
    rows = [r for r in V.mine('indep') if r.get('kind') == 'run']
    if not rows:
        print('indep: no rows yet')
        return
    t4 = t4c()
    # unstacked T4c finals of the T4cd round-1 reviewer (verify/T4cd_r1/indep_c_final.jsonl), read-only
    import os
    p = os.path.join(V.ROOT, 'verify', 'T4cd_r1', 'indep_c_final.jsonl')
    u4 = {}
    for r in V.read(p):
        if r.get('stage') == 'final' and 'test_K4' in r and r.get('variant') in ('add', 'lin', 'mlp'):
            u4.setdefault((r['variant'], r['opt'], r['lr'], r['steps']), {})[r['seed']] = r
    print('\nUnstacked reimplementation (indep.py) vs the builder (stacked), same seeds; pass mark on my runs')
    for scheme in ('multiT', 'randT'):
        for v in ('add', 'lin', 'mlp'):
            mine = {r['seed']: r for r in rows if r['scheme'] == scheme and r['variant'] == v}
            if not mine:
                continue
            ss = sorted(mine)
            bP, bH, bD = builder_PH(scheme, v)
            P = [mine[s]['P'] for s in ss]
            H = [mine[s]['H'] for s in ss]
            D = [100 * np.mean([mine[s][f'acc_K{K}_T{K}'] for K in (1, 2, 3)]) for s in ss]
            P4 = [P_t4(t4[(v, s)]) for s in ss]
            dP_b = [P[i] - bP[s] for i, s in enumerate(ss)]
            print(f'  {v} {scheme}: seeds {ss}; mine P {np.mean(P):.2f} H {np.mean(H):+.2f} D {np.mean(D):.2f}; builder same '
                  f'seeds P {np.mean([bP[s] for s in ss]):.2f} H {np.mean([bH[s] for s in ss]):+.2f} D '
                  f'{np.mean([bD[s] for s in ss]):.2f}; per-seed |P mine - builder| max {max(abs(x) for x in dP_b):.2f}; '
                  f'diverged {sum(mine[s]["diverged"] for s in ss)}')
            mark = 'PASS' if (np.mean(H) >= -5 and np.mean(P) >= THR[v]) else 'FAIL'
            print(f'      pass mark on my runs: H {np.mean(H):+.2f} (i) {"met" if np.mean(H) >= -5 else "not met"}; '
                  f'P {np.mean(P):.2f} vs {THR[v]} (ii) {"met" if np.mean(P) >= THR[v] else "not met"} -> {mark}; '
                  f'P - P_T4c(stacked) {fmt(C.paired_ci([p - q for p, q in zip(P, P4)]))}')
            rec4 = (t4[(v, 0)]['opt'], t4[(v, 0)]['lr'], t4[(v, 0)]['steps'])
            uu = u4.get((v,) + rec4, {})
            if all(s in uu for s in ss):
                PU = [P_t4(uu[s]) for s in ss]
                print(f'      fully unstacked: P - P_T4c(unstacked T4c finals of verify/T4cd_r1, same recipe; P_T4c '
                      f'{np.mean(PU):.2f}) {fmt(C.paired_ci([p - q for p, q in zip(P, PU)]))}')
            if len(ss) == 10:
                print(f'      mine - builder, paired: P {fmt(C.paired_ci(dP_b))}; H '
                      f'{fmt(C.paired_ci([H[i] - bH[s] for i, s in enumerate(ss)]))}')
            alpha = [mine[s].get('alpha') for s in ss if mine[s].get('alpha') is not None]
            if alpha:
                print(f'      add alpha (mine) {np.mean(alpha):+.3f} +- {np.std(alpha):.3f}')


def alt_summary():
    rr = V.mine('alt_recipe')
    if not rr:
        print('alt_recipe: no rows yet')
        return
    import os
    t4n = {}
    for r in V.builder('t4cd_extrap_neartie') + V.builder('t4cd_extrap'):
        if r.get('protocol') in ('neartie', 'final', 'shared') and 'test_K4' in r and 'error' not in r:
            t4n[(r['variant'], r['opt'], r['lr'], r['steps'], r['seed'])] = r
    print('\nAlternative recipes (Adam 0.003 / 20,000 and, for mlp, / 5,000; NOT in the SPEC): T5 schemes at T4c\'s '
          'best-extrapolating near-tied recipes')
    for pr in sorted({r['protocol'] for r in rr}):
        for v in ('add', 'lin', 'mlp'):
            acc, runs = {}, {}
            for r in rr:
                if r['protocol'] == pr and r['variant'] == v:
                    if r['kind'] == 'eval':
                        acc.setdefault(r['seed'], {})[(r['K'], r['T'])] = r['test_acc']
                    elif r['kind'] == 'run':
                        runs[r['seed']] = r
            if len(runs) < 10:
                continue
            P = [100 * np.mean([acc[s][(K, K)] for K in (4, 5, 6)]) for s in SEEDS]
            H = [100 * np.mean([acc[s][(K, K + 2)] - acc[s][(K, K)] for K in (1, 2, 3)]) for s in SEEDS]
            D = [100 * np.mean([acc[s][(K, K)] for K in (1, 2, 3)]) for s in SEEDS]
            st_ = 20000 if '-20k-' in pr else 5000
            ref = [t4n.get((v, 'adam', 0.003, st_, s)) for s in SEEDS]
            P4 = [P_t4(r) for r in ref] if all(ref) else None
            div = sum(runs[s]['diverged'] for s in SEEDS)
            line = (f'  {v} {pr}: H {fmt(C.paired_ci(H))}; P {fmt(C.paired_ci(P))}; D {np.mean(D):.2f}; diverged {div}')
            if P4:
                line += (f'; T4c at this recipe P {np.mean(P4):.2f}; P - P_T4c(this recipe) '
                         f'{fmt(C.paired_ci([p - q for p, q in zip(P, P4)]))}; would (ii) at 0.9 x this recipe\'s '
                         f'P_T4c ({0.9 * np.mean(P4):.2f}) be met: {np.mean(P) >= 0.9 * np.mean(P4)}')
            print(line)
            print(f'      per-seed P {[round(float(x), 1) for x in P]}')
            print(f'      path: ' + ', '.join(f"{k} {np.mean([runs[s][k] for s in SEEDS]):.3f}"
                                            for k in ('alpha', 'path_F_norm', 'path_G2_norm') if k in runs[0]))


def main(argc: int, *argv: str) -> int:
    tot_eq = tot = 0
    for mine, ref in (('rerun_main', ('t5_multiT', 't5_randT')),
                      ('rerun_extra', ('t5_check_randT', 't5_check_multiT', 't5_randT', 't5_multiT')),
                      ('rerun_long', ('t5_posthoc_long',))):
        if V.mine(mine):
            e, n = compare(mine, ref)
            tot_eq += e
            tot += n
    print(f'TOTAL bit-for-bit reruns: {tot_eq} of {tot} rows equal in every field')
    indep_summary()
    alt_summary()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
