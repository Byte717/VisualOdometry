"""Reviewer summary (T3 round 1): counts and comparisons from the rerun records in this folder.
Run (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python summarize.py
"""
import glob
import os
from collections import defaultdict

import numpy as np

import vrec
from vrec import C


def mark(c):
    return 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')


def fmt(c):
    return f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['wins']}/{c['n']} {mark(c)}"


def main(argc: int, *argv: str) -> int:
    print('A. bit-for-bit reproduction with the builder code and stack composition')
    tot = eq = 0
    for p in sorted(glob.glob(os.path.join(vrec.HERE, 'rerun_repro_*.jsonl'))):
        rows = vrec.read(p)
        rr = [r for r in rows if 'bit_equal' in r]
        miss = sum(1 for r in rows if r.get('repro_missing_original'))
        bad = [r for r in rr if not r['bit_equal']]
        tot += len(rr); eq += len(rr) - len(bad)
        stages = sorted({r.get('stage') for r in rr})
        print(f'  {os.path.basename(p)}: {len(rr) - len(bad)}/{len(rr)} rows bit-equal (stages {stages}); '
              f'rows without an original: {miss}')
        for r in bad[:5]:
            diff = {k: (r[k], r['orig'][k]) for k in r['orig'] if r.get(k) != r['orig'][k]}
            print('    differs:', r.get('stage'), r.get('arm'), r.get('cfg'), r.get('seed'), diff)
    print(f'  total: {eq}/{tot} rows bit-equal')
    # stage 1 at 20k: 5,000-step checkpoint rows vs the builder's 5k stage 1 (different stack size: 6 vs 9 nets)
    s1 = vrec.mine('s1_20k_shard0') + vrec.mine('s1_20k_shard1')
    b1 = {(r['cfg'], r['K'], r['seed']): r for r in vrec.builder('t3_pointer') if r['stage'] == 's1' and r['steps'] == 5000}
    d = [abs(r['val'] - b1[(r['cfg'], r['K'], r['seed'])]['val']) for r in s1 if r['steps'] == 5000]
    print(f'  s1_20k 5,000-step rows vs builder 5k stage 1 (6-net vs 9-net stacks): {sum(x == 0 for x in d)}/{len(d)} '
          f'bit-equal; max |val diff| {100 * max(d):.2f} points; mean {100 * np.mean(d):.3f}')
    b20 = {(r['cfg'], r['K'], r['seed']): r for r in vrec.builder('t3_pointer') if r['stage'] == 's1' and r['steps'] == 20000}
    d = [(r['cfg'], r['K'], r['seed'], r['val'], b20[(r['cfg'], r['K'], r['seed'])]['val']) for r in s1
         if r['steps'] == 20000 and (r['cfg'], r['K'], r['seed']) in b20]
    print(f'  s1_20k 20,000-step rows of the builder\'s 4 configs: {sum(a == b for *_, a, b in d)}/{len(d)} bit-equal; '
          f'max |diff| {100 * max(abs(a - b) for *_, a, b in d):.2f} points')

    print('\nB. independent reimplementation (unstacked, torch.optim), pointer width 64')
    ind = vrec.mine('rerun_indep_pointer') + vrec.mine('rerun_indep_pointer_rest')
    by = defaultdict(dict)
    for r in ind:
        by[(r['K'], r['arm'])][r['seed']] = r
    b = defaultdict(dict)
    for r in vrec.builder('t3_pointer'):
        if r['stage'] == 'final' and r['width'] == 64:
            b[(r['K'], r['arm'])][r['seed']] = r
    for (K, arm), dd in sorted(by.items()):
        s = sorted(dd)
        x = np.array([100 * dd[k]['test'] for k in s]); y = np.array([100 * b[(K, arm)][k]['test'] for k in s])
        print(f'  K {K} {arm:15s} seeds {s[0]}-{s[-1]} (n={len(s)}): own {x.mean():.2f} +- {x.std(ddof=1) if len(s) > 1 else 0:.2f}, '
              f'builder {y.mean():.2f}; mean |own - builder| per seed {np.abs(x - y).mean():.2f} points; diverged {sum(dd[k]["diverged"] for k in s)}')
    for K in (3, 4):
        for a, bb in (('sc-loop', 'sc-plain-param'), ('sc-loop', 'sc-plain-same'), ('sc-loop', 'sc-plain-flop')):
            da, db = by.get((K, a), {}), by.get((K, bb), {})
            s = sorted(set(da) & set(db))
            if len(s) == 10:
                c = C.paired_ci([100 * (da[k]['test'] - db[k]['test']) for k in s])
                cb = C.paired_ci([100 * (b[(K, a)][k]['test'] - b[(K, bb)][k]['test']) for k in s])
                print(f'  independent K {K} {a} - {bb}: {fmt(c)}   (builder {fmt(cb)})')

    print('\nC. independent extrapolation reruns (seeds 0, 1)')
    for r in vrec.mine('rerun_indep_extrap'):
        print(f"  {r['arm']:14s} s{r['seed']}: " + ' '.join(f"K{K} {100 * r[f'test_K{K}']:.2f}({100 * r[f'orig_test_K{K}']:.2f})"
                                                       for K in range(1, 7)))
        if r['arm'] == 'ex-loop':
            print('      K bits zeroed (K = 4, 5, 6): ' + ' '.join(f"{100 * r[f'test_K{K}_Kbits_zeroed']:.2f}" for K in (4, 5, 6)))
            for K in (2, 5):
                print(f'      share pred == pi^T(s) on the K = {K} test set, T = 1..6: ' +
                      ' '.join(f"{100 * r[f'agree_piT_T{T}_onK{K}']:.1f}" for T in range(1, 7)))
        if r['arm'] == 'ex-plain-param':
            for K in (4, 5, 6):
                print(f'      plain pred == pi^k(s) on K = {K}, k = 1..3: ' +
                      ' '.join(f"{100 * r[f'plain_pred_eq_pi{k}_onK{K}']:.1f}" for k in (1, 2, 3)))

    print('\nD. independent CNN reruns (seeds 0, 1)')
    rows = vrec.mine('rerun_indep_cnn')
    for r in rows:
        if r['stage'] in ('base', 'ft-final', 'sc-final'):
            print(f"  {r['stage']:8s} {r.get('arm', ''):9s} s{r['seed']}: test {100 * r['test']:.2f} (builder {100 * r['orig_test']:.2f})")
        if r['stage'] == 'fp-check':
            print(f"  function-preservation (zero add / lin loops at T = 3 vs base), s{r['seed']}: max |logit diff| {r['max_abs_diff']:.1e}")
    zs = [r for r in rows if r['stage'] == 'zs']
    if zs:
        dd = np.array([r['drop_pts'] for r in zs]); od = np.array([r['orig_drop_pts'] for r in zs])
        print(f'  zero-shot cells x seeds 0-1: {len(zs)}; own drop range {dd.min():.1f}-{dd.max():.1f}, builder '
              f'{od.min():.1f}-{od.max():.1f}; cells with a drop >= 0.5 points: {(dd >= 0.5).sum()}/{len(zs)}; '
              f'Spearman(own drop, builder drop) {C.spearman(dd, od):+.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
