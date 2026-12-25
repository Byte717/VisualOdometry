"""verify_E34_r1: independent re-computation of the E3 / E4 headline numbers from the builder's JSONL.

Read-only on results/e3_importance.jsonl and results/e4_allocate.jsonl. Written by the reviewer, not the
builder: it does not import the builder's analysis functions (only common.paired_ci / common.spearman).
Prints to stdout. No test reads, no training.
"""
import collections
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'code'))
import common as C  # noqa: E402

GRAD = ('gn', 'gn_pw', 'U_tr', 'U_va', 'gsnr', 'taylor', 'fisher')
BASE = ('idx', 'nparams', 'frob', 'srank', 'erank')
NETS = ('mlp_digits10', 'mlp_planted', 'mlp_global', 'cnn_digits10')
TUNE = (100, 101, 102)
FIN = tuple(range(10))


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return 0.0
    return C.spearman(a, b)


def score(r, k):
    return r['scores'][k] if k in r['scores'] else r['baselines'][k]


def verdict31(c):
    return 'WORKS' if (c['mean'] >= 0.2 and c['lo'] > 0) else ('FAILS' if c['hi'] < 0.2 else 'UNCLEAR')


def verdict4(c):
    return 'WORKS' if (c['mean'] >= 0.5 and c['lo'] > 0) else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')


def fmt(c):
    return f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"


def e3(drop_readout=False):
    by = {}
    for r in C.read_jsonl('e3_importance'):
        if r.get('kind') == 'score':
            by[(r['net'], r['seed'])] = r
    sl = slice(0, -1) if drop_readout else slice(None)
    out = {}
    for t in ('G_rank', 'G_prune'):
        pooled = []
        for net in NETS:
            tu = [by[(net, s)] for s in TUNE]
            fi = [by[(net, s)] for s in FIN]
            mt = {k: np.mean([rho(score(r, k)[sl], r['truth'][t][sl]) for r in tu]) for k in GRAD + BASE}
            sign = {k: 1.0 if mt[k] >= 0 else -1.0 for k in mt}
            bb = max(BASE, key=lambda k: abs(mt[k]))
            bg = max(GRAD, key=lambda k: abs(mt[k]))
            ob = [sign[bb] * rho(score(r, bb)[sl], r['truth'][t][sl]) for r in fi]
            og = [sign[bg] * rho(score(r, bg)[sl], r['truth'][t][sl]) for r in fi]
            d = [a - b for a, b in zip(og, ob)]
            c = C.paired_ci(d)
            pooled.append(d)
            selfr = C.paired_ci([rho(r['scores']['U_va'][sl], r['truth'][t][sl]) for r in fi])
            out[(t, net)] = (bb, mt[bb], bg, mt[bg], c, selfr)
            print(f'  {t:8s} {net:13s} base {bb:7s} ({mt[bb]:+.3f}) grad {bg:7s} ({mt[bg]:+.3f}) '
                  f'diff {fmt(c)} {verdict31(c):7s} | self rho(U_va,G) {fmt(selfr)}')
        ps = np.mean(np.array(pooled), 0)
        c = C.paired_ci(ps)
        print(f'  {t:8s} pooled diff {fmt(c)} {verdict31(c)}')
        his = [C.paired_ci(ps, seed=s)['hi'] for s in range(50)]
        print(f'           pooled CI upper over 50 bootstrap seeds: min {min(his):+.4f} max {max(his):+.4f}; '
              f'share >= 0.2: {np.mean(np.array(his) >= 0.2):.2f}')
    return out


def e4():
    rows = [r for r in C.read_jsonl('e4_allocate') if r.get('kind') == 'arm' and r.get('split') == 'final']
    keys = collections.Counter((r['net'], r['seed'], r['method'], r['frac'], r['arm'], r['k']) for r in rows)
    print('  duplicate keys:', sum(1 for v in keys.values() if v > 1))
    print('  test read in ftlr trials:', sum(1 for r in C.read_jsonl('e4_allocate')
                                             if r.get('kind') == 'ftlr_trial' and r.get('test0') is not None))
    print('  lr_ft per net:', {n: sorted({r['lr_ft'] for r in rows if r['net'] == n}) for n in NETS})
    by = {(r['net'], r['seed'], r['method'], r['frac'], r['arm'], r['k']): r for r in rows}
    # budget usage per arm, per net
    print('  kept/B (min over seeds) per net, method, frac:')
    for net in NETS:
        for m in ('rank', 'prune'):
            for f in (0.25, 0.1):
                parts = []
                for a in ('uniform', 'global', 'prop_U', 'prop_taylor', 'inv_U', 'inv_taylor', 'greedy'):
                    xs = [r['kept_frac_of_budget'] for k, r in by.items() if k[0] == net and k[2] == m and k[3] == f
                          and k[4] == a]
                    parts.append(f'{a}={min(xs):.3f}/{np.mean(xs):.3f}')
                print(f'    {net:13s} {m:5s} {f}: ' + ' '.join(parts))
    seeds = {n: sorted({k[1] for k in by if k[0] == n}) for n in NETS}
    common = sorted(set.intersection(*[set(v) for v in seeds.values()]))
    print('  seeds:', seeds, 'common', common)
    counts = collections.Counter()
    for key in ('test0', 'test_ft'):
        print(f'  == {key}')
        for m in ('rank', 'prune'):
            for f in (0.25, 0.1):
                for p in ('prop_U', 'prop_taylor'):
                    line = []
                    per = {}
                    for b in ('uniform', 'global'):
                        for net in NETS:
                            d = [100 * (by[(net, s, m, f, p, None)][key] - by[(net, s, m, f, b, None)][key])
                                 for s in seeds[net]]
                            per[(b, net)] = verdict4(C.paired_ci(d))
                        dp = [np.mean([100 * (by[(n, s, m, f, p, None)][key] - by[(n, s, m, f, b, None)][key])
                                       for n in NETS]) for s in common]
                        c = C.paired_ci(dp)
                        per[(b, 'pooled')] = verdict4(c)
                        line.append(f'{p}-{b} pooled {fmt(c)} {verdict4(c)}')
                    for net in NETS + ('pooled',):
                        vu, vg = per[('uniform', net)], per[('global', net)]
                        both = 'WORKS' if vu == vg == 'WORKS' else ('FAILS' if 'FAILS' in (vu, vg) else 'UNCLEAR')
                        if net != 'pooled':
                            counts[(key, p, both)] += 1
                        else:
                            line.append(f'H4(both) pooled {both}')
                    print(f'    {m} {f}: ' + ' | '.join(line))
    print('  H4 cell counts (beat both), 16 cells per arm:', dict(counts))


def main(argc: int, *argv: str) -> int:
    print('# E3, all layers (as the builder)')
    e3(False)
    print('# E3, readout layer excluded (reviewer robustness check, not pre-registered)')
    e3(True)
    print('# E4')
    e4()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
