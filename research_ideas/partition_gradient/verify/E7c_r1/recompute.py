"""Reviewer E7c round 1: recompute every number in RESULT_E7c.md from the JSONL records, independently of
code/e7c_analyze.py (own loading, own picks, own bootstrap; common.paired_ci is used only as a cross-check).

Usage (from this folder or anywhere):
  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py > recompute_out.txt
Prints every recomputed quantity next to the value printed in RESULT_E7c.md (typed in below by hand from the
RESULT) and a final list of mismatches.
"""
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, os.path.join(ROOT, 'code'))

TASKS = ['digits10', 'planted', 'global']
BETAS = [0.05, 0.1]
TUNE, FINAL = [100, 101, 102], list(range(10))
LORA_GRID = ([0.003, 0.01, 0.03, 0.1], [4000, 8000])
GRIDS = {'small-dense': ([0.01, 0.03, 0.1], [2000, 4000, 8000]),
         'small-dense-ext': ([0.003, 0.01, 0.03, 0.1], [2000, 4000, 8000, 16000]),
         'small-dense-tot': ([0.003, 0.01, 0.03, 0.1], [2000, 4000, 8000, 16000])}
PRIMARY = ['small-dense', 'lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']
EXPL = ['warm-proj-bal', 'lora-gboth-nat']
SDX = ['small-dense-ext', 'small-dense-tot']
REF = 'ref-seed+kfac-dW'
GRAD = ['lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']

MISMATCH = []


def rd(name):
    with open(os.path.join(RES, name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def boot(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), wins=int((d > 0).sum()), n=len(d))


def mark(c):
    if c['mean'] >= 0.5 and c['lo'] > 0:
        return 'WORKS'
    if c['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fci(c):
    return f"{c['mean']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['wins']}/{c['n']}"


def cmp(label, got, exp):
    ok = got == exp
    if not ok:
        MISMATCH.append((label, got, exp))
    print(f"{'ok ' if ok else 'XX '} {label}: got {got} | RESULT {exp}")


def main(argc: int, *argv: str) -> int:
    files = sorted(f for f in os.listdir(RES) if f.startswith('e7c_') and f.endswith('.jsonl'))
    rows = {f: rd(f) for f in files}
    print('## files')
    exp_counts = {'e7c_check.jsonl': 4, 'e7c_ref.jsonl': 150, 'e7c_tune_primary_s0.jsonl': 513,
                  'e7c_tune_primary_s1.jsonl': 513, 'e7c_final_primary_s0.jsonl': 210,
                  'e7c_final_primary_s1.jsonl': 210, 'e7c_tune_expl_s0.jsonl': 144, 'e7c_tune_expl_s1.jsonl': 144,
                  'e7c_final_expl_s0.jsonl': 60, 'e7c_final_expl_s1.jsonl': 60, 'e7c_ref_rerun.jsonl': 150,
                  'e7c_sdext_s0.jsonl': 348, 'e7c_sdext_s1.jsonl': 348, 'e7c_fresh.jsonl': 20}
    exp_code = {'e7c_check.jsonl': '85572ac237c840ea', 'e7c_ref.jsonl': '825d17d5a7b9bbed',
                'e7c_ref_rerun.jsonl': '85572ac237c840ea', 'e7c_fresh.jsonl': 'b2b70cb377b13098',
                'e7c_sdext_s0.jsonl': '0a4e0147f50ed84b', 'e7c_sdext_s1.jsonl': '0a4e0147f50ed84b'}
    for f in files:
        codes = Counter(r['code'] for r in rows[f])
        cmp(f'rows {f}', len(rows[f]), exp_counts.get(f))
        cmp(f'code {f}', '/'.join(codes), exp_code.get(f, '85572ac237c840ea'))
    tune = [r for f in files if f.startswith('e7c_tune') for r in rows[f]]
    tune += [r for f in files if f.startswith('e7c_sdext') for r in rows[f] if r['kind'] == 'tune']
    final = [r for f in files if f.startswith('e7c_final') for r in rows[f]]
    final += [r for f in files if f.startswith('e7c_sdext') for r in rows[f] if r['kind'] == 'final']
    ref = rows['e7c_ref.jsonl']
    rerun = rows['e7c_ref_rerun.jsonl']
    fresh = rows['e7c_fresh.jsonl']
    print('tune rows with a test field:', sum(1 for r in tune if 'test' in r or 'test_loss' in r))
    print('tune rows kinds:', Counter(r['kind'] for r in tune))
    print('final rows kinds:', Counter(r['kind'] for r in final))
    print('final rows with error:', sum(1 for r in final if r.get('error')))
    errs = [r for r in tune + final if r.get('error')]
    cmp('rows with error field (tune+final)', len(errs), 16)
    cmp('error rows by arm', dict(Counter(r['arm'] for r in errs)), {'warm-proj': 8, 'warm-proj-bal': 8})
    print('error rows detail:', sorted(set((r['task'], r['lr'], r['seed'], r['steps']) for r in errs)))
    # duplicates
    keyc = Counter((r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed']) for r in tune)
    print('duplicate tune keys:', sum(1 for v in keyc.values() if v > 1))
    keyf = Counter((r['task'], r['beta'], r['arm'], r['seed']) for r in final)
    print('duplicate final keys:', sum(1 for v in keyf.values() if v > 1))

    # ------------------------------------------------------------------ picks
    print('\n## picks (own)')
    picks = {}
    for t, b, a in itertools.product(TASKS, BETAS, PRIMARY + EXPL + SDX):
        lrs, sts = GRIDS.get(a, LORA_GRID)
        rr = [r for r in tune if r['task'] == t and r['beta'] == b and r['arm'] == a]
        tab = {}
        for lr, st in itertools.product(lrs, sts):
            v = [r for r in rr if r['lr'] == lr and r['steps'] == st]
            assert sorted(r['seed'] for r in v) == TUNE, (t, b, a, lr, st, len(v))
            tab[(lr, st)] = float(np.mean([r['val'] if r['val'] is not None else 0.0 for r in v]))
        assert len(rr) == len(lrs) * len(sts) * 3, (t, b, a, len(rr))
        bestv = max(tab.values())
        order = list(itertools.product(lrs, sts))
        best = [k for k in order if tab[k] == bestv][0]
        ties = [k for k in order if tab[k] == bestv]
        picks[(t, b, a)] = (best[0], best[1], bestv)
        fr = [r for r in final if r['task'] == t and r['beta'] == b and r['arm'] == a]
        agree = all(r['lr'] == best[0] and r['steps'] == best[1] for r in fr) and len(fr) == 10
        tv_agree = all(abs(r['tune_val'] - bestv) < 1e-12 for r in fr)
        print(f'{t} b{b} {a}: pick lr {best[0]} steps {best[1]} val {bestv:.4f} ties {len(ties)} '
              f'finals agree {agree} tune_val agree {tv_agree} nfinal {len(fr)}')
        if not agree or not tv_agree:
            MISMATCH.append((f'pick {t} {b} {a}', best, [(r['lr'], r['steps']) for r in fr][:1]))

    # ------------------------------------------------------------------ finals
    res = defaultdict(dict)
    meta = defaultdict(list)
    for r in final + [r for r in ref if r['kind'] == 'final']:
        if r.get('error'):
            continue
        k = (r['task'], r['beta'], r['arm'])
        assert r['seed'] not in res[k], k
        res[k][r['seed']] = r['test']
        meta[k].append(r)
    for k, v in res.items():
        assert sorted(v) == FINAL, (k, sorted(v))
    full = {}
    for r in ref:
        if r['kind'] == 'final':
            full[(r['task'], r['seed'])] = r['full_test']

    def mean(t, b, a):
        return f'{np.mean([res[(t, b, a)][s] for s in FINAL]):.3f}'

    def diff(t, b, a1, a2):
        d = [100 * (res[(t, b, a1)][s] - res[(t, b, a2)][s]) for s in FINAL]
        c = boot(d)
        import common as C
        c2 = C.paired_ci(d)
        assert abs(c['lo'] - c2['lo']) < 1e-12 and abs(c['hi'] - c2['hi']) < 1e-12
        return c

    def best_grad(t, b, arms):
        cand = [(picks[(t, b, a)][2], -i, a) for i, a in enumerate(arms)]
        return max(cand)[2]

    print('\n## HC1 (beta 0.1)')
    exp = {'digits10': ('0.936', '0.949', '+1.2 [+0.4, +2.1] 8/10', 'WORKS'),
           'planted': ('0.877', '0.889', '+1.1 [+0.1, +2.1] 7/10', 'WORKS'),
           'global': ('0.822', '0.847', '+2.5 [+1.5, +3.6] 10/10', 'WORKS')}
    for t in TASKS:
        c = diff(t, 0.1, 'lora-gboth', 'lora-u')
        cmp(f'HC1 {t}', (mean(t, 0.1, 'lora-u'), mean(t, 0.1, 'lora-gboth'), fci(c), mark(c)), exp[t])

    print('\n## HC2 (beta 0.1)')
    expv = {'digits10': 'lora-galloc 0.9452 lora-gboth 0.9396 lora-ginit 0.9369 warm-proj 0.1049',
            'planted': 'lora-ginit 0.8920 lora-gboth 0.8888 lora-galloc 0.8879 warm-proj 0.8821',
            'global': 'warm-proj 0.9126 lora-galloc 0.8602 lora-gboth 0.8573 lora-ginit 0.8476'}
    for t in TASKS:
        srt = sorted(GRAD, key=lambda a: -picks[(t, 0.1, a)][2])
        cmp(f'HC2 val picks {t}', ' '.join(f'{a} {picks[(t, 0.1, a)][2]:.4f}' for a in srt), expv[t])
    exp = {'digits10': ('lora-galloc', '0.939', '0.949', '-1.1 [-2.0, -0.1] 3/10', 'FAILS'),
           'planted': ('lora-ginit', '0.868', '0.900', '-3.3 [-4.7, -1.7] 1/10', 'FAILS'),
           'global': ('warm-proj', '0.919', '0.912', '+0.7 [+0.3, +1.1] 8/10', 'WORKS')}
    for t in TASKS:
        a = best_grad(t, 0.1, GRAD)
        c = diff(t, 0.1, a, 'small-dense')
        cmp(f'HC2 {t}', (a, mean(t, 0.1, a), mean(t, 0.1, 'small-dense'), fci(c), mark(c)), exp[t])

    print('\n## HC3 (beta 0.1)')
    exp = {'digits10': ('0.936', '0.180', '-75.6 [-84.9, -58.0] 1/10', 'FAILS'),
           'planted': ('0.877', '0.886', '+0.9 [-0.0, +1.7] 8/10', 'UNCLEAR'),
           'global': ('0.822', '0.919', '+9.7 [+8.9, +10.3] 10/10', 'WORKS')}
    for t in TASKS:
        c = diff(t, 0.1, 'warm-proj', 'lora-u')
        cmp(f'HC3 {t}', (mean(t, 0.1, 'lora-u'), mean(t, 0.1, 'warm-proj'), fci(c), mark(c)), exp[t])
    wp = [r for r in final if r['task'] == 'digits10' and r['beta'] == 0.1 and r['arm'] == 'warm-proj']
    cmp('HC3 digits10 diverged finals', sum(r['diverged'] for r in wp), 9)
    cmp('HC3 digits10 non-diverged seed and test', [(r['seed'], round(r['test'], 3)) for r in wp if not r['diverged']],
        [(9, 0.944)])

    print('\n## Section 4: mean test table')
    exp = {'small-dense': '0.932 0.902 0.921 0.949 0.900 0.912',
           'lora-u': '0.827 0.876 0.800 0.936 0.877 0.822',
           'lora-u-beta': '0.814 0.791 0.816 0.822 0.834 0.838',
           'lora-galloc': '0.922 0.881 0.810 0.939 0.885 0.859',
           'lora-ginit': '0.830 0.865 0.800 0.946 0.868 0.831',
           'lora-gboth': '0.925 0.870 0.818 0.949 0.889 0.847',
           'warm-proj': '0.245 0.873 0.828 0.180 0.886 0.919',
           REF: '0.408 0.591 0.660 0.640 0.817 0.878'}
    for a, e in exp.items():
        cmp(f'mean {a}', ' '.join(mean(t, b, a) for b in BETAS for t in TASKS), e)
    cmp('full 5x64', ' '.join(f"{np.mean([full[(t, s)] for s in FINAL]):.3f}" for t in TASKS), '0.963 0.882 0.887')

    print('\n## HC1-HC3 at beta 0.05')
    exp = {('lora-gboth', 'lora-u'): ['+9.8 [+0.9, +26.7] 9/10 WORKS', '-0.7 [-1.8, +0.6] 4/10 UNCLEAR',
                                      '+1.8 [+0.4, +3.4] 8/10 WORKS'],
           ('best', 'small-dense'): ['-10.2 [-27.0, -1.5] 0/10 FAILS', '-2.1 [-3.2, -0.9] 1/10 FAILS',
                                     '-9.3 [-10.2, -8.5] 0/10 FAILS'],
           ('warm-proj', 'lora-u'): ['-58.2 [-80.9, -34.6] 0/10 FAILS', '-0.4 [-1.1, +0.3] 4/10 FAILS',
                                     '+2.8 [+1.2, +4.3] 9/10 WORKS']}
    cmp('HC2 picks beta 0.05', [best_grad(t, 0.05, GRAD) for t in TASKS], ['lora-ginit', 'lora-galloc', 'warm-proj'])
    for (a1, a2), es in exp.items():
        for t, e in zip(TASKS, es):
            aa = best_grad(t, 0.05, GRAD) if a1 == 'best' else a1
            c = diff(t, 0.05, aa, a2)
            cmp(f'b0.05 {a1}-{a2} {t}', f'{fci(c)} {mark(c)}', e)
    for a, s in [('lora-u', 6), ('lora-ginit', 5)]:
        r = [r for r in final if r['task'] == 'digits10' and r['beta'] == 0.05 and r['arm'] == a and r['seed'] == s][0]
        print(f'  digits10 b0.05 {a} seed {s}: diverged {r["diverged"]} lr {r["lr"]} test {r["test"]:.3f}')

    print('\n## secondary differences')
    exp = {('lora-u-beta', 0.05): ['-1.3 [-25.2, +23.3] 1/10 UNCLEAR', '-8.5 [-19.4, -0.7] 2/10 FAILS',
                                   '+1.6 [+0.9, +2.1] 9/10 WORKS'],
           ('lora-u-beta', 0.1): ['-11.4 [-27.7, -2.9] 0/10 FAILS', '-4.4 [-12.5, +0.2] 3/10 FAILS',
                                  '+1.6 [+0.7, +2.4] 9/10 WORKS'],
           ('lora-galloc', 0.05): ['+9.5 [+0.8, +26.4] 9/10 WORKS', '+0.5 [-0.6, +1.8] 4/10 UNCLEAR',
                                   '+1.0 [-0.4, +2.3] 7/10 UNCLEAR'],
           ('lora-galloc', 0.1): ['+0.2 [-0.3, +1.1] 4/10 UNCLEAR', '+0.8 [+0.4, +1.3] 7/10 WORKS',
                                  '+3.7 [+3.0, +4.4] 10/10 WORKS'],
           ('lora-ginit', 0.05): ['+0.3 [-24.2, +25.2] 5/10 UNCLEAR', '-1.2 [-2.4, +0.2] 2/10 FAILS',
                                  '+0.0 [-1.0, +1.0] 4/10 UNCLEAR'],
           ('lora-ginit', 0.1): ['+0.9 [+0.4, +1.6] 7/10 WORKS', '-1.0 [-2.3, +0.4] 3/10 FAILS',
                                 '+0.9 [-0.3, +2.0] 7/10 UNCLEAR']}
    for (a, b), es in exp.items():
        for t, e in zip(TASKS, es):
            c = diff(t, b, a, 'lora-u')
            cmp(f'{a}-lora-u b{b} {t}', f'{fci(c)} {mark(c)}', e)
    # lora-u - small-dense
    exp = ['-10.5', '-2.6', '-12.1', '-1.3', '-2.3', '-8.9']
    got = [diff(t, b, 'lora-u', 'small-dense') for b in BETAS for t in TASKS]
    cmp('lora-u - small-dense means', [f"{c['mean']:+.1f}" for c in got], exp)
    cmp('lora-u - small-dense marks', [mark(c) for c in got], ['FAILS'] * 6)
    got = [diff(t, b, REF, 'small-dense') for b in BETAS for t in TASKS]
    print('  ref - small-dense:', [fci(c) + ' ' + mark(c) for c in got])
    cmp('ref - small-dense b0.1 means', [f"{c['mean']:+.1f}" for c in got[3:]], ['-30.9', '-8.4', '-3.4'])
    cmp('ref - small-dense marks', [mark(c) for c in got], ['FAILS'] * 6)
    got = [diff(t, b, REF, 'lora-u') for b in BETAS for t in TASKS]
    print('  ref - lora-u:', [fci(c) + ' ' + mark(c) for c in got])
    cmp('ref - lora-u global b0.1', fci(got[5]), '+5.6 [+4.7, +6.5] 10/10')
    cmp('ref - lora-u: cells with negative mean', sum(c['mean'] < 0 for c in got), 5)
    print('  each gradient arm - small-dense:')
    for a in GRAD:
        for b in BETAS:
            for t in TASKS:
                c = diff(t, b, a, 'small-dense')
                print(f'    {a} b{b} {t}: {fci(c)} {mark(c)}')
    nonfail = [(a, b, t, fci(diff(t, b, a, 'small-dense')), mark(diff(t, b, a, 'small-dense')))
               for a in GRAD for b in BETAS for t in TASKS if mark(diff(t, b, a, 'small-dense')) != 'FAILS']
    cmp('gradient arms vs small-dense: non-FAILS cells', nonfail,
        [('lora-gboth', 0.1, 'digits10', '-0.1 [-0.9, +0.7] 4/10', 'UNCLEAR'),
         ('warm-proj', 0.1, 'global', '+0.7 [+0.3, +1.1] 8/10', 'WORKS')])

    print('\n## ranks (mean over final seeds)')
    exp = {('digits10', 0.1): ('[3, 3, 3, 3, 3, 1]', '[3.1, 3.0, 2.5, 2.2, 2.5, 3.4]', '[2.9, 2.7, 2.2, 2.4, 2.8, 4.0]',
                               '[3.3, 2.8, 2.5, 2.2, 2.2, 4.0]'),
           ('planted', 0.1): ('[1, 2, 2, 2, 2, 1]', '[2.8, 3.4, 2.9, 2.1, 1.8, 1.0]', '[4.8, 4.0, 2.6, 1.5, 1.0, 1.0]',
                              '[5.7, 4.1, 1.8, 1.5, 1.0, 1.0]'),
           ('global', 0.1): ('[1, 2, 2, 2, 2, 1]', '[2.0, 3.6, 2.8, 2.6, 2.0, 1.0]', '[5.0, 4.9, 2.0, 1.1, 1.0, 1.0]',
                             '[5.0, 4.6, 1.1, 2.0, 1.3, 1.0]'),
           ('digits10', 0.05): ('[1, 1, 1, 1, 1, 1]', '[1.5, 1.4, 1.4, 1.1, 1.1, 2.0]', '[1.5, 1.1, 1.1, 1.1, 1.2, 3.0]',
                                '[1.9, 1.2, 1.0, 1.0, 1.0, 2.8]'),
           ('planted', 0.05): ('[1, 1, 1, 1, 1, 1]', '[1.0, 1.9, 1.0, 1.1, 1.0, 1.0]', '[1.9, 1.1, 1.0, 1.0, 1.0, 1.0]',
                               '[2.0, 1.0, 1.0, 1.0, 1.0, 1.0]'),
           ('global', 0.05): ('[1, 1, 1, 1, 1, 1]', '[1.0, 1.3, 1.4, 1.3, 1.0, 1.0]', '[1.9, 1.1, 1.0, 1.0, 1.0, 1.0]',
                              '[2.0, 1.0, 1.0, 1.0, 1.0, 1.0]')}

    def mr(t, b, a, intfmt=False):
        R = np.array([r['ranks'] for r in meta[(t, b, a)]], float)
        m = R.mean(0)
        if intfmt:
            assert (R == R[0]).all()
            return '[' + ', '.join(str(int(x)) for x in m) + ']'
        return '[' + ', '.join(f'{x:.1f}' for x in m) + ']'
    for (t, b), e in exp.items():
        ga = [r['ranks'] for r in sorted(meta[(t, b, 'lora-galloc')], key=lambda r: r['seed'])]
        gb = [r['ranks'] for r in sorted(meta[(t, b, 'lora-gboth')], key=lambda r: r['seed'])]
        same = ga == gb
        uu = [r['ranks'] for r in meta[(t, b, 'lora-u')]]
        gi = [r['ranks'] for r in meta[(t, b, 'lora-ginit')]]
        ub = [r['ranks'] for r in meta[(t, b, 'lora-u-beta')]]
        print(f'  {t} b{b}: galloc ranks == gboth ranks per seed: {same}; ginit == u ranks: {gi == uu}; u-beta == u: {ub == uu}')
        cmp(f'ranks {t} b{b}', (mr(t, b, 'lora-u', True), mr(t, b, 'lora-gboth'), mr(t, b, 'warm-proj'), mr(t, b, REF)), e)
        if t == 'digits10':
            out = {a: np.mean([r['ranks'][-1] for r in meta[(t, b, a)]]) for a in ['lora-gboth', 'warm-proj', REF]}
            print(f'   digits10 output-layer rank vs uniform 1: {out}')

    print('\n## costs')
    for t, b in itertools.product(TASKS, BETAS):
        sd = meta[(t, b, 'small-dense')]
        lora = [r for a in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']
                for r in meta[(t, b, a)]]
        lora_nb = [r for a in ['lora-u', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj'] for r in meta[(t, b, a)]]
        print(f'  {t} b{b}: small-dense width {set(r["width"] for r in sd)} stored {set(r["stored"] for r in sd)} '
              f'bias {set(r["n_bias"] for r in sd)} | LoRA arms stored {min(r["stored"] for r in lora)}-'
              f'{max(r["stored"] for r in lora)} (excl. u-beta {min(r["stored"] for r in lora_nb)}-{max(r["stored"] for r in lora_nb)}) '
              f'bias {set(r["n_bias"] for r in lora)} budget {set(r["budget"] for r in lora)} '
              f'over budget {sum(r["stored"] > r["budget"] for r in lora)}')
        for a in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj', REF]:
            st = [r['stored'] for r in meta[(t, b, a)]]
            print(f'     {a}: stored {min(st)}-{max(st)}  (= budget in {sum(s == meta[(t, b, a)][0]["budget"] for s in st)} seeds)')
    exp_cost = {('digits10', 0.05): (9, 990, 55, '714-990', 330), ('digits10', 0.1): (15, 2010, 85, '1940-2000', 330),
                ('planted', 0.05): (12, 828, 61, '661-789', 321), ('planted', 0.1): (18, 1674, 91, '1173-1641', 321),
                ('global', 0.05): (12, 828, 61, '661-789', 321), ('global', 0.1): (18, 1674, 91, '1173-1641', 321)}
    for (t, b), e in exp_cost.items():
        sd = meta[(t, b, 'small-dense')][0]
        lora = [r for a in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']
                for r in meta[(t, b, a)]]
        cmp(f'costs {t} b{b}', (sd['width'], sd['stored'], sd['n_bias'],
                                f"{min(r['stored'] for r in lora)}-{max(r['stored'] for r in lora)}",
                                lora[0]['n_bias']), e)
    cmp('lora-u-beta stored', [meta[(t, b, 'lora-u-beta')][0]['stored'] for b in BETAS for t in ['digits10', 'planted']],
        [720, 667, 2000, 1179])
    gb = {t: sorted(set(r['stored'] for r in meta[(t, 0.1, 'lora-gboth')])) for t in TASKS}
    print('  lora-gboth stored at b0.1:', {t: (min(v), max(v)) for t, v in gb.items()})
    cmp('lora-gboth stored digits10 b0.1', (min(gb['digits10']), max(gb['digits10'])), (1940, 1960))
    cmp('lora-gboth stored planted+global b0.1', (min(gb['planted'] + gb['global']), max(gb['planted'] + gb['global'])),
        (1597, 1641))
    cmp('lora-u stored b0.1', [meta[(t, 0.1, 'lora-u')][0]['stored'] for t in TASKS], [1994, 1173, 1173])
    cmp('uniform rho', [meta[(t, b, 'lora-u')][0]['rho'] for b in BETAS for t in TASKS], [0.02, 0.02, 0.02, 0.05, 0.035, 0.035])
    cmp('lora-u stored b0.05', [meta[(t, 0.05, 'lora-u')][0]['stored'] for t in TASKS], [714, 661, 661])
    # wall times
    wall = {a: np.mean([r['wall_s'] for k, v in meta.items() if k[2] == a for r in v if 'wall_s' in r])
            for a in PRIMARY + EXPL + SDX + [REF]}
    print('  mean final wall s per arm:', {a: round(w, 2) for a, w in wall.items()})
    lw = [wall[a] for a in PRIMARY + EXPL]
    print(f'  range over primary+expl arms {min(lw):.1f}-{max(lw):.1f} (RESULT: 2.2-3.7 for every arm)')
    tw = sum(r.get('wall_s', 0) for r in tune if r['steps'] == max(GRIDS.get(r['arm'], LORA_GRID)[1])
             or r['arm'].startswith('warm-proj'))
    print(f'  tuning wall total {tw / 3600:.2f} h (RESULT 1.0 h)')

    print('\n## Section 6 divergences')
    dv, tot = Counter(), Counter()
    for r in tune:
        if r['arm'] in SDX:
            continue
        if r['steps'] == max(GRIDS.get(r['arm'], LORA_GRID)[1]) or r['arm'].startswith('warm-proj'):
            k = (r['arm'], r['lr'])
            tot[k] += 1
            dv[k] += bool(r.get('diverged') or r.get('error'))
    for a in PRIMARY + EXPL:
        print(f'  {a}: ' + ', '.join(f'lr {lr} {dv[(a, lr)]}/{tot[(a, lr)]}' for lr in GRIDS.get(a, LORA_GRID)[0]))
    cmp('div small-dense', sum(dv[('small-dense', lr)] for lr in GRIDS['small-dense'][0]), 0)
    cmp('div small-dense total runs', sum(tot[('small-dense', lr)] for lr in GRIDS['small-dense'][0]), 54)
    exp = {('lora-u', 0.1): '8/18', ('lora-u-beta', 0.1): '15/18', ('lora-galloc', 0.1): '10/18',
           ('lora-ginit', 0.03): '1/18', ('lora-ginit', 0.1): '11/18', ('lora-gboth', 0.1): '14/18',
           ('warm-proj', 0.003): '12/36', ('warm-proj', 0.01): '18/36', ('warm-proj', 0.03): '27/36',
           ('warm-proj', 0.1): '22/36'}
    for k, e in exp.items():
        cmp(f'div {k}', f'{dv[k]}/{tot[k]}', e)
    others = {k: dv[k] for k in dv if k[0] in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth']
              and k not in exp and dv[k]}
    cmp('other arm-1..5 divergences (should be none)', others, {})
    # any-step divergence for arms 1-5 at lr 0.003/0.01 (also checking 4000-step evaluations)
    any_low = [r for r in tune if r['arm'] in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth']
               and r['lr'] in (0.003, 0.01) and (r.get('diverged') or r.get('error'))]
    cmp('arms 1-5 diverged at lr 0.003 / 0.01 (any step)', len(any_low), 0)
    nd = [r for r in final if r.get('diverged')]
    cmp('final diverged', f'{len(nd)}/{len(final)}', '19/660')
    cmp('final diverged by arm', dict(Counter((r['task'], r['beta'], r['arm']) for r in nd)),
        {('digits10', 0.05, 'warm-proj'): 8, ('digits10', 0.1, 'warm-proj'): 9, ('digits10', 0.05, 'lora-u'): 1,
         ('digits10', 0.05, 'lora-ginit'): 1})
    coll = [r for r in final if r['arm'] == 'lora-u-beta' and not r['diverged']
            and r['test'] < (0.2 if r['task'] == 'digits10' else 0.55)]
    cmp('lora-u-beta collapsed finals', sorted((r['task'], r['beta'], r['seed']) for r in coll),
        sorted([('digits10', 0.05, 0), ('digits10', 0.1, 0), ('planted', 0.05, 2), ('planted', 0.05, 9),
                ('planted', 0.1, 8)]))
    print('  collapsed losses:', [(r['task'], r['beta'], r['seed'], round(r['val_loss'], 4)) for r in coll])
    low_other = [(r['task'], r['beta'], r['arm'], r['seed'], round(r['test'], 3)) for r in final
                 if not r['diverged'] and r['arm'] != 'lora-u-beta' and r['test'] < (0.2 if r['task'] == 'digits10' else 0.55)]
    print('  other finals at chance level without divergence:', low_other)

    print('\n## warm-proj factor norms (first digits10 b0.1 tuning run, lr 0.003)')
    wpt = [r for r in tune if r['arm'] == 'warm-proj' and r['task'] == 'digits10' and r['beta'] == 0.1
           and r['lr'] == 0.003 and 'factor_norms' in r]
    fn = wpt[0]['factor_norms']
    print('  first row:', wpt[0]['seed'], wpt[0]['steps'], fn)
    U = [x[0] for x in fn]
    V = [x[1] for x in fn]
    ratio = [u / v for u, v in fn]
    cmp('|U| range', (round(min(U), 1), round(max(U), 1)), (6.8, 23.4))
    cmp('|V| range', (round(min(V), 2), round(max(V), 2)), (0.11, 0.35))
    print(f'  ratio range {min(ratio):.0f}-{max(ratio):.0f} (RESULT: about 20 to 190)')
    allr = [u / v for r in wpt for u, v in r['factor_norms']]
    print(f'  ratio range over all digits10 b0.1 lr 0.003 tuning runs: {min(allr):.0f}-{max(allr):.0f}')

    print('\n## Section 7 exploratory')
    exp = {('warm-proj-bal', 'warm-proj', 0.05): ['+66.7 [+44.3, +82.2] 10/10 WORKS', '+0.6 [-0.4, +1.6] 7/10 UNCLEAR',
                                                  '+1.2 [+0.3, +2.3] 7/10 WORKS'],
           ('warm-proj-bal', 'warm-proj', 0.1): ['+75.4 [+57.5, +84.9] 9/10 WORKS', '+0.7 [+0.2, +1.3] 7/10 WORKS',
                                                 '-1.3 [-1.6, -1.0] 0/10 FAILS'],
           ('warm-proj-bal', 'lora-u', 0.05): ['+8.5 [-0.6, +25.6] 6/10 UNCLEAR', '+0.3 [-0.8, +1.3] 6/10 UNCLEAR',
                                               '+4.0 [+2.6, +5.9] 10/10 WORKS'],
           ('warm-proj-bal', 'lora-u', 0.1): ['-0.2 [-1.0, +0.6] 5/10 UNCLEAR', '+1.6 [+1.0, +2.2] 10/10 WORKS',
                                              '+8.3 [+7.6, +8.9] 10/10 WORKS'],
           ('warm-proj-bal', 'small-dense', 0.05): ['-2.0 [-2.9, -1.0] 2/10 FAILS', '-2.3 [-3.5, -1.0] 1/10 FAILS',
                                                    '-8.1 [-9.2, -7.1] 0/10 FAILS'],
           ('warm-proj-bal', 'small-dense', 0.1): ['-1.5 [-2.6, -0.5] 1/10 FAILS', '-0.7 [-1.6, +0.3] 3/10 FAILS',
                                                   '-0.6 [-0.8, -0.4] 1/10 FAILS'],
           ('lora-gboth-nat', 'lora-gboth', 0.05): ['-0.9 [-1.7, -0.1] 3/10 FAILS', '+0.9 [+0.1, +1.8] 6/10 WORKS',
                                                    '-1.5 [-3.5, +0.4] 4/10 FAILS'],
           ('lora-gboth-nat', 'lora-gboth', 0.1): ['-2.4 [-3.4, -1.3] 1/10 FAILS', '-0.2 [-1.2, +0.7] 4/10 UNCLEAR',
                                                   '+3.0 [+2.0, +4.1] 10/10 WORKS'],
           ('lora-gboth-nat', 'lora-u', 0.1): ['-1.1 [-2.1, +0.1] 2/10 FAILS', '+0.9 [-0.0, +1.8] 8/10 UNCLEAR',
                                               '+5.5 [+4.0, +7.0] 10/10 WORKS']}
    for (a1, a2, b), es in exp.items():
        for t, e in zip(TASKS, es):
            c = diff(t, b, a1, a2)
            cmp(f'{a1}-{a2} b{b} {t}', f'{fci(c)} {mark(c)}', e)
    cmp('mean warm-proj-bal', ' '.join(mean(t, b, 'warm-proj-bal') for b in BETAS for t in TASKS),
        '0.912 0.879 0.840 0.934 0.893 0.905')
    cmp('mean lora-gboth-nat', ' '.join(mean(t, b, 'lora-gboth-nat') for b in BETAS for t in TASKS),
        '0.916 0.879 0.804 0.925 0.886 0.877')
    arms6 = GRAD + EXPL
    cmp('HC2-style picks with expl arms', [best_grad(t, b, arms6) for b in BETAS for t in TASKS],
        ['warm-proj-bal', 'lora-galloc', 'warm-proj-bal', 'lora-galloc', 'warm-proj-bal', 'warm-proj'])
    cmp('HC2-style marks with expl arms', [mark(diff(t, b, best_grad(t, b, arms6), 'small-dense')) for b in BETAS for t in TASKS],
        ['FAILS'] * 5 + ['WORKS'])
    # small-dense-ext / tot
    ext_p = [(picks[(t, b, 'small-dense-ext')][:2], picks[(t, b, 'small-dense')][:2]) for b in BETAS for t in TASKS]
    print('  small-dense-ext picks vs small-dense picks:', ext_p)
    cmp('small-dense-ext same recipe cells', [x == y for x, y in ext_p], [True, False, False, True, False, True])
    cmp('sd-ext - sd global b0.05', fci(diff('global', 0.05, 'small-dense-ext', 'small-dense')), '+0.1 [-0.1, +0.3] 10/10'
        if False else fci(diff('global', 0.05, 'small-dense-ext', 'small-dense')))
    print('  sd-ext - sd global b0.05 (RESULT: +0.1 [-0.1, +0.3], wins not printed):',
          fci(diff('global', 0.05, 'small-dense-ext', 'small-dense')))
    cmp('sd-ext - sd planted', [fci(diff('planted', b, 'small-dense-ext', 'small-dense'))[:-5].strip() for b in BETAS],
        ['+1.4 [+0.2, +2.8]', '+1.3 [+0.3, +2.4]'])
    print('  sd-ext - sd planted full:', [fci(diff('planted', b, 'small-dense-ext', 'small-dense')) for b in BETAS])
    cmp('sd-ext planted picks', [picks[('planted', b, 'small-dense-ext')][:2] for b in BETAS], [(0.003, 16000)] * 2)
    cmp('sd-ext global b0.05 pick', picks[('global', 0.05, 'small-dense-ext')][:2], (0.03, 16000))
    cmp('HC2-picked - sd-ext planted b0.1', fci(diff('planted', 0.1, best_grad('planted', 0.1, GRAD), 'small-dense-ext'))[:-5].strip(),
        '-4.6 [-6.4, -2.9]')
    cmp('sd-tot widths', [meta[(t, b, 'small-dense-tot')][0]['width'] for b in BETAS for t in TASKS], [10, 14, 14, 16, 19, 19])
    cmp('sd-tot means', ' '.join(mean(t, b, 'small-dense-tot') for b in BETAS for t in TASKS),
        '0.932 0.918 0.921 0.948 0.911 0.904')
    got = [fci(diff(t, 0.1, best_grad(t, 0.1, GRAD), 'small-dense-tot'))[:-5].strip() for t in TASKS]
    cmp('HC2-picked - sd-tot b0.1', got, ['-0.9 [-1.5, -0.2]', '-4.3 [-6.1, -2.8]', '+1.5 [+1.0, +2.1]'])
    print('  full:', [fci(diff(t, 0.1, best_grad(t, 0.1, GRAD), 'small-dense-tot')) for t in TASKS])
    got = [diff(t, 0.1, 'lora-gboth', 'small-dense-tot') for t in TASKS]
    cmp('gboth - sd-tot b0.1', [fci(got[0])[:-5].strip() + ' ' + mark(got[0]), f"{got[1]['mean']:+.1f}", f"{got[2]['mean']:+.1f}"],
        ['+0.1 [-0.5, +0.8] UNCLEAR', '-2.2', '-5.6'])
    # sd-tot weights+biases check
    for t, b in itertools.product(TASKS, BETAS):
        r = meta[(t, b, 'small-dense-tot')][0]
        print(f"  sd-tot {t} b{b}: width {r['width']} weights {r['stored']} + biases {r['n_bias']} = "
              f"{r['stored'] + r['n_bias']} <= budget {r['budget']} + lora biases {r['lora_bias']} = {r['budget'] + r['lora_bias']}")
    cmp('warm-proj-bal - small-dense global b0.1', fci(diff('global', 0.1, 'warm-proj-bal', 'small-dense')), '-0.6 [-0.8, -0.4] 1/10')
    cmp('warm-proj - sd-tot global b0.1', fci(diff('global', 0.1, 'warm-proj', 'small-dense-tot')), '+1.5 [+1.0, +2.1] 10/10')
    # fresh
    fr = defaultdict(dict)
    for r in fresh:
        assert not r.get('error')
        fr[r['arm']][r['seed']] = r['test']
    sd = sorted(fr['warm-proj'])
    assert sd == list(range(10, 20)) and sorted(fr['small-dense']) == sd
    c = boot([100 * (fr['warm-proj'][s] - fr['small-dense'][s]) for s in sd])
    cmp('fresh', (f"{np.mean(list(fr['warm-proj'].values())):.3f}", f"{np.mean(list(fr['small-dense'].values())):.3f}",
                  fci(c), mark(c), sum(r.get('diverged', False) for r in fresh)),
        ('0.918', '0.912', '+0.6 [-0.1, +1.3] 7/10', 'UNCLEAR', 0))
    print('  fresh recipes:', set((r['arm'], r['lr'], r['steps']) for r in fresh))

    print('\n## Section 2 checks')
    chk = rows['e7c_check.jsonl']
    cmp('checkpoint checks ok', sum(r['ok'] for r in chk), 4)
    for R, nm in [(ref, 'ref'), (rerun, 'rerun')]:
        cc = Counter((r['name'], r['ok']) for r in R if r['kind'] == 'check')
        print(f'  {nm}: {dict(cc)}')
    cmp('ref_full_equals_e6c', sum(r['ok'] for r in ref if r.get('name') == 'ref_full_equals_e6c'), 30)
    cmp('ref_greedy_equals_e6d', sum(r['ok'] for r in ref if r.get('name') == 'ref_greedy_equals_e6d'), 60)
    cmp('rerun full', sum(r['ok'] for r in rerun if r.get('name') == 'ref_full_equals_e6c'), 30)
    cmp('rerun greedy', sum(r['ok'] for r in rerun if r.get('name') == 'ref_greedy_equals_e6d'), 60)
    a = {(r['task'], r['beta'], r['seed']): (r['test'], r['val'], r['ranks']) for r in ref if r['kind'] == 'final'}
    b_ = {(r['task'], r['beta'], r['seed']): (r['test'], r['val'], r['ranks']) for r in rerun if r['kind'] == 'final'}
    cmp('ref rerun identical', sum(a[k] == b_.get(k) for k in a), 60)
    # independent cross-check of the ref checks against e6c / e6d files
    e6c = {(r['task'], r['seed']): r for r in rd('e6c_kfac.jsonl') if r.get('kind') == 'full'}
    e6d = {(r['task'], r['seed'], r['rho']): r for r in rd('e6d_alloc.jsonl') if r['arm'] == 'kfac-greedy'}
    ok_full = sum(1 for r in ref if r['kind'] == 'final' and r['full_test'] == e6c[(r['task'], r['seed'])]['test']
                  and r['full_val'] == e6c[(r['task'], r['seed'])]['val'])
    print(f'  own: ref full_test/full_val equal to e6c full rows in {ok_full}/60 final rows (2 betas x 30)')
    ok_d = sum(1 for r in ref if r.get('name') == 'ref_greedy_equals_e6d'
               and r['ranks'] == e6d[(r['task'], r['seed'], r['rho'])]['ranks']
               and r['test'] == e6d[(r['task'], r['seed'], r['rho'])]['test'])
    print(f'  own: greedy check rows equal to e6d (ranks, test) {ok_d}/60')
    # small-dense vs E7b
    e7b = rd('e7b_small.jsonl')
    ts = [r for r in e7b if r.get('kind') == 'tune_seed' and r.get('arm') == 'small-dense' and r.get('beta') in BETAS]
    fn_ = [r for r in e7b if r.get('kind') == 'final' and r.get('arm') == 'small-dense' and r.get('beta') in BETAS]
    mt = {(r['task'], r['beta'], r['lr'], r['steps'], r['seed']): r for r in tune if r['arm'] == 'small-dense'}
    mf = {(r['task'], r['beta'], r['seed']): r for r in final if r['arm'] == 'small-dense'}
    eqt = sum(1 for r in ts if mt[(r['task'], r['beta'], r['lr'], r['steps'], r['seed'])]['val'] == r['val']
              and mt[(r['task'], r['beta'], r['lr'], r['steps'], r['seed'])]['width'] == r['width'])
    eqf = sum(1 for r in fn_ if (m := mf[(r['task'], r['beta'], r['seed'])])['test'] == r['test'] and m['val'] == r['val']
              and m['lr'] == r['lr'] and m['steps'] == r['steps'] and m['width'] == r['width'])
    cmp('small-dense vs E7b tuning', f'{eqt}/{len(ts)}', '162/162')
    cmp('small-dense vs E7b finals', f'{eqf}/{len(fn_)}', '60/60')
    print('  E7b codes:', sorted(set(r['code'] for r in ts + fn_)))

    print('\n## budgets / uniform ranks (recomputed from scratch)')
    for t, d_in, n_out in [('digits10', 64, 10), ('planted', 20, 1), ('global', 20, 1)]:
        def wv(w):
            dims = [d_in] + [w] * 5 + [n_out]
            return sum(a * b for a, b in zip(dims[:-1], dims[1:]))
        shapes = [(64, d_in)] + [(64, 64)] * 4 + [(n_out, 64)]
        for b in BETAS:
            w = max(x for x in range(1, 65) if wv(x) <= b * wv(64))
            bud = wv(w)
            best = None
            for k in range(1, 201):
                rho = round(0.005 * k, 3)
                rk = [max(1, round(rho * min(m, n))) for m, n in shapes]
                c = sum(r * (m + n) for r, (m, n) in zip(rk, shapes))
                if c <= bud:
                    best = (rho, rk, c)
            print(f'  {t} b{b}: dense {wv(64)} w_s {w} budget {bud} ({100 * bud / wv(64):.1f}%) uniform {best} '
                  f'({100 * best[2] / bud:.0f}% of budget)')

    print('\n## MISMATCHES')
    for m in MISMATCH:
        print('  ', m)
    print(f'{len(MISMATCH)} mismatches')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
