"""Reviewer (E1 round 1): recompute E1 picks, paired CIs and verdicts independently from the JSONL files.

Reads results/e1_tune.jsonl, e1_select.jsonl, e1_final.jsonl, e1_parts.jsonl (and the e1x / e1y files).
Does not import e1_analyze; uses common.paired_ci only. Writes nothing except stdout.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

TASKS = ('planted', 'global', 'digits2')
REGIMES = ('under', 'cap')
PARTS = ('random', 'kmeans-x', 'kmeans-h', 'tree-err', 'svm-diff', 'weightclust', 'coclust', 'ntk')
ONE = ('avg', 'sum', 'lam', 'fisher', 'disjoint')


def verdict(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def load(name):
    return [json.loads(l) for l in open(os.path.join(ROOT, 'results', name + '.jsonl')) if l.strip()]


def own_select(tune_rows, lrs_allowed):
    """Independent re-implementation of the LR choice and the H1.x picks (val, tuning seeds)."""
    out = {}
    for task in TASKS:
        for regime in REGIMES:
            acc = collections.defaultdict(list)
            for r in tune_rows:
                if r['task'] == task and r['regime'] == regime and r['lr'] in lrs_allowed:
                    acc[(r['arm'], r['lr'])].append((r['seed'], r['val_acc'], r['val_loss']))
            choice = {}
            for (arm, lr), v in acc.items():
                if len({s for s, _, _ in v}) != 3 or len(v) != 3:
                    raise RuntimeError(('dup or missing', task, regime, arm, lr, v))
                va, vl = np.mean([a for _, a, _ in v]), np.mean([b for _, _, b in v])
                if arm not in choice or (va, -vl) > (choice[arm][1], -choice[arm][2]):
                    choice[arm] = (lr, va, vl)
            pre = {a: v for a, v in choice.items() if '|' not in a or a.split('|')[0] in PARTS}
            one = [a for a in pre if '|' in a and a.split('|')[1] in ONE]
            key = lambda a: (pre[a][1], -pre[a][2])
            h11 = max(one, key=key)
            probe = [a for a in one if a.split('|')[0] != 'random' and a.split('|')[1] != 'disjoint']
            h12 = max(probe, key=key)
            probe_all = [a for a in one if a.split('|')[0] != 'random']
            picks = {'H1.1': h11, 'H1.2': h12, 'H1.2_ref': 'random|' + '|'.join(h12.split('|')[1:]),
                     'H1.1_probe_only': max(probe_all, key=key),
                     'H1.1_no_lam': max([a for a in one if a.split('|')[1] != 'lam'], key=key)}
            for m in ('route', 'softmix'):
                picks['H1.3_' + m] = max([a for a in pre if '|' in a and a.split('|')[1] == m], key=key)
            out[(task, regime)] = (choice, picks)
    return out


def main(argc: int, *argv: str) -> int:
    pre = argv[1] if argc > 1 else 'e1'
    tune = load('e1_tune') + (load('e1x_tune') if pre == 'e1x' else [])
    lrs = (0.01, 0.03, 0.1, 0.3) + ((0.001, 0.003) if pre == 'e1x' else ())
    mine = own_select(tune, lrs)
    sel = load(f'{pre}_select')
    bpicks = {(r['task'], r['regime']): r['picks'] for r in sel if r['kind'] == 'picks'}
    blr = {(r['task'], r['regime'], r['arm']): r['lr'] for r in sel if r['kind'] == 'lr'}
    fin_rows = load(f'{pre}_final')
    fin = {}
    dup = 0
    for r in fin_rows:
        k = (r['task'], r['regime'], r['arm'], r['seed'])
        dup += k in fin
        fin[k] = r
    print(f'[{pre}] final rows {len(fin_rows)}, unique {len(fin)}, duplicates {dup}')
    for tr, (choice, picks) in mine.items():
        mism_lr = [a for a in choice if blr.get(tr + (a,)) != choice[a][0]]
        bp = bpicks[tr]
        mism_p = {k: (bp.get(k), picks[k]) for k in bp if bp[k] != picks[k]}
        print(tr, 'LR mismatches:', mism_lr, '| pick mismatches:', mism_p)
        seeds = sorted({k[3] for k in fin if k[:2] == tr})
        # final rows must use the selected LR
        bad_lr = [(a, s) for (t, g, a, s), r in fin.items() if (t, g) == tr and r['lr'] != blr[tr + (a,)]]
        print('   final rows with LR != selected:', len(bad_lr), '| seeds', seeds)

        def vec(a, f='test_acc'):
            return np.array([fin[tr + (a, s)][f] for s in seeds])
        for h, a, ref in (('H1.1', picks['H1.1'], 'dp'), ('H1.1 probe-only', picks['H1.1_probe_only'], 'dp'),
                          ('H1.1 no-lam', picks['H1.1_no_lam'], 'dp'),
                          ('H1.2', picks['H1.2'], picks['H1.2_ref']),
                          ('H1.3 route', picks['H1.3_route'], 'dp'), ('H1.3 softmix', picks['H1.3_softmix'], 'dp'),
                          ('random|avg|R1 vs dp', 'random|avg|R1', 'dp')):
            if tr + (a, seeds[0]) not in fin:
                continue
            ci = C.paired_ci(100 * (vec(a) - vec(ref)))
            print(f'   {h:22s} {a:24s} vs {ref:16s} {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] '
                  f'W/L {ci["wins"]}/{ci["losses"]} -> {verdict(ci)}; arm test {100 * vec(a).mean():.2f}, ref {100 * vec(ref).mean():.2f}')
        # base and dp test
        print(f'   base test {100 * np.mean([fin[tr + ("dp", s)]["base_test_acc"] for s in seeds]):.2f}; '
              f'dp test {100 * vec("dp").mean():.2f}; dp - base {100 * (vec("dp") - np.array([fin[tr + ("dp", s)]["base_test_acc"] for s in seeds])).mean():+.2f}')
    # H1.4 counts (R=1 lam arm, prereg partitions)
    if pre == 'e1':
        lam_c = collections.Counter()
        n = 0
        sum_gt_avg = 0
        for (t, g, a, s), r in fin.items():
            if a.endswith('|lam|R1') and a.split('|')[0] in PARTS:
                lam_c[r['lam']] += 1
                n += 1
                sum_gt_avg += r['lam_val_acc']['1.0'] > r['lam_val_acc']['0.25']
        print('H1.4 picked-lambda counts', dict(lam_c), 'n', n, '| val sum > val avg in', sum_gt_avg)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
