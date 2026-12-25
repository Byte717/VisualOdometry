"""Reviewer recomputation for RESULT_T3.md (round 1). Own code; imports no t3_* module.

Reads results/t3_{pointer,pointer_alt,pointer_fresh,extrap,cnn}.jsonl (read-only) and checks every number in
the RESULT tables and text against the records, plus protocol conditions (selection on val with tuning seeds,
test read once per (arm, seed), identical optimiser grid per arm, matched parameters / MACs, labels and
majority rates of regenerated pointer test sets).
Run (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py
"""
import os
from collections import Counter, defaultdict

import numpy as np
import torch

import vrec
from vrec import T, C

N_OK = 0
MISMATCH = []
NOTES = []


def chk(label, reported, computed, tol=None):
    """reported: value printed in the RESULT; computed: from the records. tol default: half a unit of the last
    printed digit (passed explicitly)."""
    global N_OK
    if isinstance(reported, str) or isinstance(computed, str) or isinstance(reported, bool):
        ok = reported == computed
    else:
        ok = abs(float(reported) - float(computed)) <= (tol if tol is not None else 1e-9) + 1e-12
    if ok:
        N_OK += 1
    else:
        MISMATCH.append(f'{label}: RESULT {reported} vs records {computed}')
        print(f'  MISMATCH {label}: RESULT {reported} vs records {computed}')


def my_ci(d, n_boot=10000, seed=0):
    """Independent re-implementation of common.paired_ci (same RNG use) to confirm the frozen function."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    b = d[idx].mean(1)
    return d.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975), int((d > 0).sum())


def ci(d):
    c = C.paired_ci(d)
    m, lo, hi, w = my_ci(d)
    assert abs(m - c['mean']) < 1e-12 and abs(lo - c['lo']) < 1e-12 and abs(hi - c['hi']) < 1e-12 and w == c['wins']
    return c


def mark(c):
    if c['mean'] >= 0.5 and c['lo'] > 0:
        return 'WORKS'
    if c['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def chk_ci(label, c, mean, lo=None, hi=None, wins=None, verdict=None, n=None):
    """Order of the optional pieces follows the RESULT tables: mean [lo, hi] wins/n MARK."""
    if isinstance(wins, str) and verdict is None:
        wins, verdict = None, wins
    if isinstance(verdict, int) and not isinstance(verdict, bool):
        verdict, n = None, verdict
    chk(label + ' mean', mean, c['mean'], 0.005 + 1e-9)
    if lo is not None:
        chk(label + ' lo', lo, c['lo'], 0.005 + 1e-9)
        chk(label + ' hi', hi, c['hi'], 0.005 + 1e-9)
    if wins is not None:
        chk(label + ' wins', wins, c['wins'])
    if n is not None:
        chk(label + ' n', n, c['n'])
    if verdict is not None:
        chk(label + ' mark', verdict, mark(c))


def head(t):
    print('\n' + '=' * 90 + '\n' + t + '\n' + '=' * 90)


def count(v, n):
    return int(round(v * n))


# ----------------------------------------------------------------------------- independent pointer checks

def decode_label(X, K, n=6):
    """Independent pointer chase on the one-hot input (numpy, no tcommon code)."""
    X = X.numpy()
    pi = X[:, :n * n].reshape(-1, n, n).argmax(2)
    s = X[:, n * n:n * n + n].argmax(1)
    assert np.allclose(X[:, :n * n].reshape(-1, n, n).sum(2), 1) and np.allclose(X[:, n * n:n * n + n].sum(1), 1)
    cur = s.copy()
    for _ in range(K):
        cur = pi[np.arange(len(cur)), cur]
    return cur, pi


def pointer_data_checks():
    head('pointer task: labels, self-loops, label balance, majority rates (regenerated, frozen pointer_task)')
    rows = vrec.builder('t3_pointer') + vrec.builder('t3_pointer_fresh')
    maj_rec = {}
    for r in rows:
        maj_rec.setdefault((r['K'], r['seed']), set()).add(round(r['test_majority'], 6))
    bad = 0
    for (K, s), vals in sorted(maj_rec.items()):
        P = T.pointer_task(n=6, K=K, seed=s)
        for split in ('va', 'te'):
            y = P['y' + split]
            lab, pi = decode_label(P['X' + split], K)
            assert (lab == y.numpy()).all(), (K, s, split)
            assert (pi != np.arange(6)[None]).all(), 'self loop'
        m = float(torch.bincount(P['yte']).max()) / len(P['yte'])
        if len(vals) != 1 or abs(list(vals)[0] - m) > 1e-9:
            bad += 1
        assert P['d_in'] == 42
    print(f'  labels recomputed independently for {2 * len(maj_rec)} val/test sets (K, seed): all equal; no self-loops; '
          f'd_in = 42; majority rate in rows equals the regenerated test set in {len(maj_rec) - bad}/{len(maj_rec)} sets')
    chk('majority rates stored = regenerated', 0, bad)
    # label balance and the size of the input space
    P = T.pointer_task(n=6, K=3, n_val=10, n_test=200000, seed=12345)
    frac = torch.bincount(P['yte']).float() / len(P['yte'])
    print(f'  label shares at K = 3 (200,000 draws): {[round(float(x), 4) for x in frac]} (uniform 1/6 = 0.1667)')
    print('  input space: 5^6 functions x 6 start nodes = 93,750 distinct inputs; a 20,000-step run draws 2.56 M '
          'training examples, so practically every val / test input also occurs in training (no held-out inputs).')
    # extrapolation test sets: labels for K = 1..6
    ex = vrec.builder('t3_extrap')
    fin = [r for r in ex if r.get('stage') == 'final']
    nbad = 0
    for s in sorted({r['seed'] for r in fin}):
        P = T.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8)
        for K in range(1, 7):
            X, y = P['make'](5000, torch.Generator().manual_seed(80_000 + 100 * s + K), K)
            lab, _ = decode_label(X[:, :42], K)
            assert (lab == y.numpy()).all()
            assert (X[:, 42:].argmax(1) == K - 1).all()
            m = float(torch.bincount(y).max()) / len(y)
            for r in fin:
                if r['seed'] == s and abs(r[f'test_majority_K{K}'] - m) > 1e-9:
                    nbad += 1
    chk('extrap majority rates stored = regenerated', 0, nbad)
    print('  extrapolation test sets K = 1..6, seeds 0-9: labels and K one-hot recomputed independently; all equal')


# ----------------------------------------------------------------------------- pointer

def picks_pointer(rows):
    head('T3.1 selection recomputed (exact counts; ties -> fewer MACs)')
    s1 = [r for r in rows if r['stage'] == 's1' and r['width'] == 64 and r['steps'] == 5000]
    out = {}
    for K in (2, 3, 4):
        by = defaultdict(dict)
        for r in s1:
            if r['K'] == K:
                by[r['cfg']][r['seed']] = r
        assert len(by) == 128 and all(set(d) == {100, 101, 102} for d in by.values())
        tab = sorted(((sum(count(d[s]['val'], 5000) for s in d), -d[100]['macs'], c) for c, d in by.items()),
                     reverse=True)
        best = tab[0]
        ties = [c for tot, _, c in tab if tot == best[0]]
        out[K] = best[2]
        print(f'  K = {K}: pick {best[2]} mean val {best[0] / 150:.2f}%  (configs tied at the top: {ties})')
        chk(f'stage-1 pick K={K}', 'mlp_12_T2', best[2])
    chk('stage-1 mean val K=2', 99.97, tab_mean(s1, 2, 'mlp_12_T2'), 0.005)
    chk('stage-1 mean val K=3', 89.09, tab_mean(s1, 3, 'mlp_12_T2'), 0.005)
    chk('stage-1 mean val K=4', 76.55, tab_mean(s1, 4, 'mlp_12_T2'), 0.005)
    by = defaultdict(set)
    for r in s1:
        if r['K'] == 2:
            by[r['cfg']].add(r['seed'])
    k2 = defaultdict(int)
    for r in s1:
        if r['K'] == 2:
            k2[r['cfg']] += count(r['val'], 5000)
    top = max(k2.values())
    top4 = sorted(k2.items(), key=lambda kv: -kv[1])[:5]
    print('  K = 2 exact stage-1 counts (out of 15,000): ' + ', '.join(f'{c} {v}' for c, v in top4))
    chk('K=2 stage-1: number of configs tied with the pick (3 others)', 3, sum(1 for v in k2.values() if v == top) - 1)
    # stage 2 picks per arm, grid identical
    s2 = [r for r in rows if r['stage'] == 's2']
    grid = {(o, lr, st) for o, lr in [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
            for st in (5000, 20000)}
    picks2 = {}
    for (w, K, arm) in sorted({(r['width'], r['K'], r['arm']) for r in s2}):
        rr = [r for r in s2 if r['width'] == w and r['K'] == K and r['arm'] == arm]
        by = defaultdict(dict)
        for r in rr:
            assert r['matched_cfg'] == 'mlp_12_T2'
            by[(r['opt'], r['lr'], r['steps'])][r['seed']] = r['val']
        assert set(by) == grid and all(set(d) == {100, 101, 102} for d in by.values()), (w, K, arm)
        order = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
        cand = sorted(((sum(count(v, 5000) for v in d.values()), -k[2], -order.index(k[:2]), k) for k, d in by.items()),
                      reverse=True)
        picks2[(w, K, arm)] = cand[0][3]
        ties = [c[3] for c in cand if c[0] == cand[0][0]]
        print(f'  stage 2 width {w} K {K} {arm:15s}: pick {cand[0][3]} val {cand[0][0] / 150:.2f}%'
              + (f'  (tied: {ties})' if len(ties) > 1 else ''))
    print('  every (width, K, arm) has the same 10-point grid x seeds 100-102: yes')
    return out, picks2


def tab_mean(s1, K, cfg):
    v = [r['val'] for r in s1 if r['K'] == K and r['cfg'] == cfg]
    assert len(v) == 3
    return 100 * np.mean(v)


def pointer(rows, picks2):
    head('T3.1 final tables')
    fin = [r for r in rows if r['stage'] == 'final']
    cnt = Counter((r['width'], r['K'], r['arm'], r['seed']) for r in fin)
    chk('final rows: one per (width, K, arm, seed)', 1, max(cnt.values()))
    chk('final rows count', 240, len(fin))
    assert all('test' in r for r in fin)
    tun = [r for r in rows if r['stage'] in ('s1', 's2')]
    chk('tuning rows carrying a test accuracy', 0, sum('test' in r for r in tun))
    chk('tuning rows: seeds outside 100-102', 0, sum(r['seed'] not in (100, 101, 102) for r in tun))
    chk('final rows: seeds outside 0-9', 0, sum(r['seed'] not in range(10) for r in fin))
    F = defaultdict(dict)
    for r in fin:
        F[(r['width'], r['K'], r['arm'])][r['seed']] = r
        assert picks2[(r['width'], r['K'], r['arm'])] == (r['opt'], r['lr'], r['steps']), r
        assert r['matched_cfg'] == 'mlp_12_T2' and not r['from_checkpoint']
    print('  every final row uses the stage-2 pick of its (width, K, arm) recomputed above: yes')

    def te(w, K, a):
        d = F[(w, K, a)]
        x = 100 * np.array([d[s]['test'] for s in range(10)])
        return x.mean(), x.std(ddof=1)

    def pd(w, K, a, b, src=None):
        src = src or F
        da, db = src[(w, K, a)], src[(w, K, b)]
        assert sorted(da) == sorted(db)
        return ci([100 * (da[s]['test'] - db[s]['test']) for s in sorted(da)])

    # section 3 table
    rep = {3: (99.97, 0.08, 99.35, 0.33, 17.29, 16.96, 17.90, (0.63, 0.42, 0.85, 10, 'WORKS')),
           4: (91.43, 1.01, 90.83, 0.85, 17.36, 16.94, 17.50, (0.60, -0.02, 1.22, 7, 'UNCLEAR')),
           2: (100.00, 0.00, 100.00, 0.00, 17.36, 16.84, 17.62, (0.00, 0.00, 0.00, 0, 'FAILS'))}
    for K, (lm, ls, pm, ps, mj, mjlo, mjhi, (d, lo, hi, w_, vd)) in rep.items():
        m, s = te(64, K, 'sc-loop')
        chk(f'HT8 K={K} loop test mean', lm, m, 0.005); chk(f'HT8 K={K} loop test sd', ls, s, 0.005)
        m, s = te(64, K, 'sc-plain-param')
        chk(f'HT8 K={K} plain-param test mean', pm, m, 0.005); chk(f'HT8 K={K} plain-param sd', ps, s, 0.005)
        maj = [100 * r['test_majority'] for r in F[(64, K, 'sc-loop')].values()]
        chk(f'K={K} majority mean', mj, np.mean(maj), 0.005)
        chk(f'K={K} majority min', mjlo, min(maj), 0.005); chk(f'K={K} majority max', mjhi, max(maj), 0.005)
        for a in ('sc-plain-same', 'sc-plain-param', 'sc-plain-flop'):
            assert [round(F[(64, K, a)][s]['test_majority'], 6) for s in range(10)] == \
                   [round(F[(64, K, 'sc-loop')][s]['test_majority'], 6) for s in range(10)]
        c = pd(64, K, 'sc-loop', 'sc-plain-param')
        chk_ci(f'HT8 K={K}', c, d, lo, hi, w_, vd, 10)
        print(f'  HT8 K={K}: {c["mean"]:+.4f} [{c["lo"]:+.4f}, {c["hi"]:+.4f}] {c["wins"]}/10 losses {c["losses"]} -> {mark(c)}')
    # recipes
    exp = {(3, 'sc-loop'): ('sgd', 0.01, 20000), (3, 'sc-plain-param'): ('sgd', 0.03, 20000),
           (4, 'sc-loop'): ('adam', 0.003, 20000), (4, 'sc-plain-param'): ('adam', 0.003, 20000),
           (2, 'sc-loop'): ('sgd', 0.03, 5000), (2, 'sc-plain-param'): ('sgd', 0.01, 20000)}
    for (K, a), v in exp.items():
        r0 = F[(64, K, a)][0]
        chk(f'recipe K={K} {a}', str(v), str((r0['opt'], r0['lr'], r0['steps'])))
    # section 4.1
    t41 = {(64, 2): ((0.06, 0.00, 0.16, 2, 'FAILS'), (0.00, 0.00, 0.01, 1, 'FAILS'), (-0.00, -0.01, 0.00)),
           (64, 3): ((0.38, 0.28, 0.49, 10, 'FAILS'), (0.82, 0.47, 1.24, 10, 'WORKS'), (-0.19, -0.66, 0.19)),
           (64, 4): ((-1.11, -1.62, -0.62, 1, 'FAILS'), (1.64, 0.81, 2.39, 8, 'WORKS'), (-1.04, -1.61, -0.49)),
           (128, 4): ((-0.50, -0.68, -0.33, 0, 'FAILS'), (-0.20, -0.50, 0.07, 3, 'FAILS'), (0.01, -0.28, 0.36))}
    for (w, K), (a, b, c3) in t41.items():
        chk_ci(f'4.1 w{w} K{K} loop-same', pd(w, K, 'sc-loop', 'sc-plain-same'), *a)
        chk_ci(f'4.1 w{w} K{K} loop-flop', pd(w, K, 'sc-loop', 'sc-plain-flop'), *b)
        chk_ci(f'4.1 w{w} K{K} flop-param', pd(w, K, 'sc-plain-flop', 'sc-plain-param'), *c3)
    for a, v in (('sc-plain-same', 92.54), ('sc-loop', 91.43), ('sc-plain-param', 90.83), ('sc-plain-flop', 89.79)):
        chk(f'4.1 w64 K4 {a} test', v, te(64, 4, a)[0], 0.005)
    chk_ci('4.1 w128 K4 loop-param', pd(128, 4, 'sc-loop', 'sc-plain-param'), -0.19, -0.52, 0.17, None, 'FAILS')
    chk_ci('4.1 w128 K3 loop-param', pd(128, 3, 'sc-loop', 'sc-plain-param'), 0.00, 0.00, 0.01, None, 'FAILS')
    chk_ci('4.1 w128 K2 loop-param', pd(128, 2, 'sc-loop', 'sc-plain-param'), 0.00, None, None, None, 'FAILS')
    a128 = {K: [te(128, K, a)[0] for a in ('sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop')] for K in (2, 3, 4)}
    chk('w128 K2 all arms 100.00', 100.00, min(a128[2]), 0.005)
    chk('w128 K3 min arm >= 99.98', True, min(a128[3]) >= 99.975)
    chk('w128 K4 min arm', 98.51, min(a128[4]), 0.005); chk('w128 K4 max arm', 99.01, max(a128[4]), 0.005)
    chk('4.1 plain-same w64 K4 92.5', 92.5, te(64, 4, 'sc-plain-same')[0], 0.05)
    # extra listing: every secondary cell, for the review
    print('  all final cells (test %, mean +- sd):')
    for key in sorted(F):
        m, s = te(*key)
        r0 = F[key][0]
        print(f'    w{key[0]} K{key[1]} {key[2]:15s} {r0["cfg"]:10s} {r0["opt"]} {r0["lr"]} {r0["steps"]}: {m:.2f} +- {s:.2f}')
    return F


def fresh(rows, F):
    head('T3.1 fresh seeds 10-19')
    Fr = defaultdict(dict)
    chk('fresh rows', 80, len(rows))
    for r in rows:
        assert r['stage'] == 'fresh' and 10 <= r['seed'] <= 19 and 'test' in r
        Fr[(64, r['K'], r['arm'])][r['seed']] = r
        prim = F[(64, r['K'], r['arm'])][0]
        assert (prim['opt'], prim['lr'], prim['steps'], prim['cfg']) == (r['opt'], r['lr'], r['steps'], r['cfg'])
    chk('fresh: one row per (K, arm, seed)', 80, len({(r['K'], r['arm'], r['seed']) for r in rows}))
    print('  fresh runs use exactly the primary recipes: yes')
    exp = {(3, 'sc-plain-param'): (0.72, 0.47, 0.99, 10, 'WORKS'), (3, 'sc-plain-same'): (0.45, 0.25, 0.68, 9, 'UNCLEAR'),
           (3, 'sc-plain-flop'): (0.87, 0.60, 1.12, 10, 'WORKS'), (4, 'sc-plain-param'): (-0.63, -1.17, -0.10, 3, 'FAILS'),
           (4, 'sc-plain-same'): (-1.50, -2.13, -0.87, 1, 'FAILS'), (4, 'sc-plain-flop'): (0.66, -0.03, 1.43, 7, 'UNCLEAR')}
    for (K, b), e in exp.items():
        da, db = Fr[(64, K, 'sc-loop')], Fr[(64, K, b)]
        c = ci([100 * (da[s]['test'] - db[s]['test']) for s in range(10, 20)])
        chk_ci(f'fresh K{K} loop-{b}', c, *e)
    for (K, a), v in {(3, 'sc-loop'): 99.92, (3, 'sc-plain-param'): 99.20, (3, 'sc-plain-same'): 99.47,
                      (4, 'sc-loop'): 90.69, (4, 'sc-plain-param'): 91.33, (4, 'sc-plain-same'): 92.20}.items():
        chk(f'fresh K{K} {a} test', v, 100 * np.mean([r['test'] for r in Fr[(64, K, a)].values()]), 0.005)
    return Fr


def alt(rows, prows, F):
    head('T3.1 exploratory alt arm')
    s1 = [r for r in prows if r['stage'] == 's1' and r['steps'] == 20000]
    by = defaultdict(lambda: defaultdict(dict))
    for r in s1:
        by[r['K']][r['cfg']][r['seed']] = r['val']
    chk('20k stage-1 configs', 4, len(by[3]))
    print('  configs at 20k:', sorted(by[3]))
    rng = {K: [100 * np.mean(list(d.values())) for d in by[K].values()] for K in (2, 3, 4)}
    chk('20k K3 min', 97.6, min(rng[3]), 0.05); chk('20k K3 max', 99.3, max(rng[3]), 0.05)
    chk('20k K4 min', 80.7, min(rng[4]), 0.05); chk('20k K4 max', 83.7, max(rng[4]), 0.05)
    # the 20k stage-1 configs versus mlp_12_T2 at the same budget (Adam 0.001 / 20000, from the stage-2 rows)
    s2 = [r for r in prows if r['stage'] == 's2' and r['width'] == 64 and r['arm'] == 'sc-loop'
          and r['opt'] == 'adam' and r['lr'] == 0.001 and r['steps'] == 20000]
    print('  Adam 0.001 / 20,000 steps, mean val over seeds 100-102 (exact counts out of 15,000):')
    for K in (2, 3, 4):
        m12 = sum(count(r['val'], 5000) for r in s2 if r['K'] == K)
        others = {c: sum(count(v, 5000) for v in d.values()) for c, d in by[K].items()}
        print(f'    K = {K}: mlp_12_T2 {m12} ({m12 / 150:.3f}%); ' +
              ', '.join(f'{c} {v} ({v / 150:.3f}%)' for c, v in sorted(others.items(), key=lambda kv: -kv[1])))
        if K == 3:
            NOTES.append(f'At Adam 0.001 / 20,000 steps (the pre-registered stage-1 budget), K = 3: mlp_12_T2 '
                         f'{m12} / 15000 correct, mlp_14_T5 {others["mlp_14_T5"]} / 15000.')
    Fa = defaultdict(dict)
    for r in rows:
        if r['stage'] == 'final':
            Fa[r['K']][r['seed']] = r
    divs = [r for r in rows if r['stage'] == 's2' and r['diverged']]
    runs = {(r['K'], r['opt'], r['lr'], r['seed']) for r in divs}
    chk('alt stage-2 diverged rows', 26, len(divs))
    print(f'  alt stage 2: {len(divs)} diverged rows = {len(runs)} diverged runs out of '
          f'{len({(r["K"], r["opt"], r["lr"], r["seed"]) for r in rows if r["stage"] == "s2"})} runs '
          f'(rows: {sum(1 for r in rows if r["stage"] == "s2")}); optimisers: {sorted({(r["opt"], r["lr"]) for r in divs})}')
    exp = {3: ('mlp_14_T5', 99.09, 0.63, (-0.26, -0.63, 0.11, 5, 'FAILS'), (-0.88, -1.28, -0.53, 0, 'FAILS')),
           4: ('mlp_14_T5', 90.65, 1.92, (-0.18, -1.40, 0.90, 7, 'UNCLEAR'), (-0.78, -1.81, 0.21, 4, 'FAILS')),
           2: ('mlp_25_T5', 99.93, 0.19, (-0.07, -0.19, 0.00, 0, 'FAILS'), (-0.07, -0.19, 0.00, 0, 'FAILS'))}
    for K, (cfg, m, s, e1, e2) in exp.items():
        d = Fa[K]
        chk(f'alt K{K} cfg', cfg, d[0]['cfg'])
        x = 100 * np.array([d[k]['test'] for k in range(10)])
        chk(f'alt K{K} test mean', m, x.mean(), 0.005); chk(f'alt K{K} test sd', s, x.std(ddof=1), 0.005)
        pp = F[(64, K, 'sc-plain-param')]
        assert all(pp[k]['depth'] == d[k]['plain_param_depth'] for k in range(10))
        chk_ci(f'alt K{K} - plain-param', ci([100 * (d[k]['test'] - pp[k]['test']) for k in range(10)]), *e1)
        lp = F[(64, K, 'sc-loop')]
        chk_ci(f'alt K{K} - primary loop', ci([100 * (d[k]['test'] - lp[k]['test']) for k in range(10)]), *e2)
    chk('alt MAC ratio 3.2x', 3.2, Fa[3][0]['macs'] / 33024, 0.05)
    # alt stage-2 recipe pick recomputed
    for K in (2, 3, 4):
        rr = [r for r in rows if r['stage'] == 's2' and r['K'] == K]
        b = defaultdict(dict)
        for r in rr:
            b[(r['opt'], r['lr'], r['steps'])][r['seed']] = count(r['val'], 5000)
        best = max(b.items(), key=lambda kv: (sum(kv[1].values()), -kv[0][2]))
        print(f'  alt stage 2 K={K}: pick {best[0]}, final used {(Fa[K][0]["opt"], Fa[K][0]["lr"], Fa[K][0]["steps"])}')
        chk(f'alt K{K} recipe = val pick', str(best[0]), str((Fa[K][0]['opt'], Fa[K][0]['lr'], Fa[K][0]['steps'])))


# ----------------------------------------------------------------------------- matching, costs

def matching():
    head('parameter and MAC matching (own formulas)')
    def mlp_params(d_in, widths, n_out):
        dims = [d_in] + widths + [n_out]
        return sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))

    def mlp_macs(d_in, widths, n_out):
        dims = [d_in] + widths + [n_out]
        return sum(a * b for a, b in zip(dims[:-1], dims[1:]))
    out = {}
    for w, din in ((64, 42), (128, 42), (64, 50)):
        base_p = mlp_params(din, [w] * 5, 6)
        path = (w * w + w) + (w * din + din)            # mlp path, i = 1: G1 (w -> w), G2 (w -> d_in)
        loop_p = base_p + path
        blk = din * w + w * w                           # layers 1..2
        loop_m = lambda TT, blk=blk, w=w, din=din: TT * blk + (TT - 1) * (w * w + w * din) + 3 * w * w + w * 6
        n_extra = int(round(path / (w * w + w)))
        out[(w, din)] = (base_p, path, loop_p, n_extra, loop_m)
        print(f'  w {w}, d_in {din}: base {base_p}, path {path}, loop {loop_p}; plain-param depth {5 + n_extra} '
              f'params {mlp_params(din, [w] * (5 + n_extra), 6)} ({100 * (mlp_params(din, [w] * (5 + n_extra), 6) / loop_p - 1):+.1f}%)')
        for TT in (2, 3):
            lm = loop_m(TT)
            depths = {d: mlp_macs(din, [w] * d, 6) for d in range(5, 16)}
            closest = min(depths, key=lambda d: abs(depths[d] - lm))
            formula = 5 + (TT - 1) * 4
            print(f'    T = {TT}: loop MACs {lm}; formula plain-flop depth {formula} MACs {depths[formula]} '
                  f'({100 * (depths[formula] / lm - 1):+.1f}%); MAC-closest depth {closest} MACs {depths[closest]} '
                  f'({100 * (depths[closest] / lm - 1):+.1f}%)')
    b, path, lp, ne, lm = out[(64, 42)]
    chk('2.5 path params w64', 6890, path); chk('2.5 n_extra w64', 2, ne)
    chk('2.5 loop params w64', 26672, lp); chk('2.5 plain_d7 params', 28102, mlp_params(42, [64] * 7, 6))
    chk('2.5 +5.4%', 5.4, 100 * (28102 / 26672 - 1), 0.05)
    b, path, lp, ne, lm = out[(128, 42)]
    chk('2.5 n_extra w128', 1, ne); chk('2.5 w128 plain', 88838, mlp_params(42, [128] * 6, 6)); chk('2.5 w128 loop', 94256, lp)
    chk('2.5 -5.7%', -5.7, 100 * (88838 / 94256 - 1), 0.05)
    chk('2.5 flop MACs', 35840, mlp_macs(42, [64] * 9, 6)); chk('2.5 loop MACs', 33024, out[(64, 42)][4](2))
    chk('2.5 +8.5%', 8.5, 100 * (35840 / 33024 - 1), 0.05)
    d8 = mlp_macs(42, [64] * 8, 6)
    NOTES.append(f'plain-flop for the i = 1 pick: depth 9 = {35840} MACs (+8.5%); depth 8 = {d8} MACs '
                 f'({100 * (d8 / 33024 - 1):+.1f}%) is closer. RESULT 2.5 / 7.5 call depth 9 "the closest depth".')
    chk('RESULT claim: depth 9 is the MAC-closest depth for i = 1 (w64)', True,
        abs(35840 - 33024) <= abs(d8 - 33024))
    return out


def costs(F, prows):
    head('section 5 costs')
    exp = {(64, 3, 'sc-loop'): (26672, 33024, 2.536e11), (64, 2, 'sc-loop'): (26672, 33024, 6.341e10),
           (64, 3, 'sc-plain-same'): (19782, 19456, 1.494e11), (64, 2, 'sc-plain-same'): (19782, 19456, 3.736e10),
           (64, 3, 'sc-plain-param'): (28102, 27648, 2.123e11), (64, 2, 'sc-plain-param'): (28102, 27648, 2.123e11),
           (64, 4, 'sc-plain-param'): (28102, 27648, 2.123e11),
           (64, 3, 'sc-plain-flop'): (36422, 35840, 2.753e11), (64, 2, 'sc-plain-flop'): (36422, 35840, 6.881e10),
           (128, 3, 'sc-loop'): (94256, 115200, 8.847e11), (128, 2, 'sc-loop'): (94256, 115200, 2.212e11),
           (128, 3, 'sc-plain-same'): (72326, 71680, 5.505e11), (128, 2, 'sc-plain-same'): (72326, 71680, 1.376e11),
           (128, 3, 'sc-plain-param'): (88838, 88064, 6.763e11), (128, 2, 'sc-plain-param'): (88838, 88064, 1.691e11),
           (128, 3, 'sc-plain-flop'): (138374, 137216, 1.054e12), (128, 2, 'sc-plain-flop'): (138374, 137216, 2.635e11)}
    for k, (p, m, tm) in exp.items():
        r = F[k][0]
        chk(f'cost {k} params', p, r['params']); chk(f'cost {k} macs', m, r['macs'])
        chk(f'cost {k} train MACs', tm, r['train_macs'], 0.0005 * tm + 0.5e9 if tm < 1e12 else 0.0005e12)
        chk(f'cost {k} train MACs formula', 3 * r['macs'] * 128 * r['steps'], r['train_macs'])
    for K in (3, 4):
        for a in ('sc-loop', 'sc-plain-same', 'sc-plain-flop'):
            r4, r3 = F[(64, 4, a)][0], F[(64, 3, a)][0]
            chk(f'cost K3 = K4 train MACs {a}', r3['train_macs'], r4['train_macs'])


# ----------------------------------------------------------------------------- divergence / checks

def sanity(name, rows, code):
    errs = sum('error' in r for r in rows)
    codes = Counter(r.get('code') for r in rows)
    print(f'  {name}: {len(rows)} rows, {errs} error rows, code ids {dict(codes)}')
    chk(f'{name} error rows', 0, errs)
    chk(f'{name} code identity', code, list(codes)[0] if len(codes) == 1 else str(codes))
    md = [r['check_maxdiff'] for r in rows if 'check_maxdiff' in r]
    nan = [r for r in rows if 'check_maxdiff' in r and r['check_maxdiff'] != r['check_maxdiff']]
    return md, nan


def checks_and_div(prows, arows, frows, xrows, crows):
    head('sections 1, 2.3, 6: row counts, code identities, built-in checks, divergences')
    md, nan = sanity('t3_pointer', prows, 'b1a0e92895258834')
    chk('pointer rows', 2148, len(prows))
    chk('pointer max check', 0.0, max(x for x in md if x == x))
    chk('pointer skipped checks', 60, len(nan)); chk('pointer skipped all s2', True, all(r['stage'] == 's2' for r in nan))
    md, nan = sanity('t3_pointer_alt', arows, '4480d474569d619b')
    chk('alt max check', 0.0, max(x for x in md if x == x)); chk('alt skipped', 90, len(nan))
    chk('alt skipped all s2', True, all(r['stage'] == 's2' for r in nan))
    md, nan = sanity('t3_pointer_fresh', frows, '81e769f638b56b51')
    chk('fresh max check', 0.0, max(md)); chk('fresh skipped', 0, len(nan))
    md, nan = sanity('t3_extrap', xrows, 'ec012e7841265835')
    chk('extrap max check', 0.0, max(x for x in md if x == x)); chk('extrap skipped', 105, len(nan))
    chk('extrap skipped all s2', True, all(r['stage'] == 's2' for r in nan))
    md, nan = sanity('t3_cnn', crows, '55ce823831551de4')
    by = defaultdict(list)
    for r in crows:
        if 'check_maxdiff' in r and r['check_maxdiff'] == r['check_maxdiff']:
            by[r['stage']].append(r['check_maxdiff'])
    print('  CNN check_maxdiff by stage: ' + ', '.join(f'{k} {max(v):.1e} (n={len(v)})' for k, v in sorted(by.items())))
    chk('CNN max check (sc-s1) 7.0e-3', 7.0e-3, max(by['sc-s1']), 0.05e-3)
    chk('CNN other stages <= 2.0e-3', True, max(max(v) for k, v in by.items() if k != 'sc-s1') <= 2.05e-3)
    fins = [r for r in crows if r['stage'].endswith('final')]
    chk('CNN finals all have check', True, all(r['check_maxdiff'] == r['check_maxdiff'] for r in fins))
    chk('CNN final max 9.0e-4', 9.0e-4, max(r['check_maxdiff'] for r in fins), 0.05e-4)
    sk = Counter(r['stage'] for r in nan)
    chk('CNN skipped ft-s1', 12, sk.get('ft-s1', 0)); chk('CNN skipped sc-s1', 39, sk.get('sc-s1', 0))
    chk('CNN skipped other', 51, sum(sk.values()))
    # every final row of pointer / extrap has a finite check
    for nm, rr in (('pointer', prows), ('alt', arows), ('extrap', xrows)):
        f = [r for r in rr if r['stage'] == 'final']
        chk(f'{nm} final rows checked and 0', True, all(r['check_maxdiff'] == 0.0 for r in f))
    # divergences
    s1 = [r for r in prows if r['stage'] == 's1']
    chk('pointer s1 5k rows', 1152, sum(r['steps'] == 5000 for r in s1))
    chk('pointer s1 20k rows', 36, sum(r['steps'] == 20000 for r in s1))
    chk('pointer s1 diverged', 0, sum(r['diverged'] for r in s1))
    dv = [r for r in prows if r['stage'] == 's2' and r['diverged']]
    print('  pointer stage-2 diverged rows: ' + '; '.join(f"w{r['width']} K{r['K']} {r['arm']} {r['opt']} {r['lr']} "
                                                         f"steps {r['steps']} seed {r['seed']}" for r in dv))
    lab = Counter((r['width'], r['K'], r['arm']) for r in dv)
    chk('div w64 K3 param', 1, lab.get((64, 3, 'sc-plain-param'), 0))
    chk('div w128 K3 flop', 1, lab.get((128, 3, 'sc-plain-flop'), 0))
    chk('div w128 K4 loop', 1, lab.get((128, 4, 'sc-loop'), 0))
    chk('div w128 K4 flop', 1, lab.get((128, 4, 'sc-plain-flop'), 0))
    chk('pointer final diverged', 0, sum(r['diverged'] for r in prows if r['stage'] == 'final'))
    chk('alt final diverged', 0, sum(r['diverged'] for r in arows if r['stage'] == 'final'))
    chk('fresh diverged', 0, sum(r['diverged'] for r in frows))
    xs1 = [r for r in xrows if r['stage'] == 's1']
    chk('extrap s1 rows', 192, len(xs1)); chk('extrap s1 diverged', 0, sum(r['diverged'] for r in xs1))
    xd = Counter(r['arm'] for r in xrows if r['stage'] == 's2' and r['diverged'])
    for a, n in (('ex-loop', 4), ('ex-loop-fixT', 6), ('ex-plain-flop', 5), ('ex-plain-param', 1), ('ex-plain-same', 0)):
        chk(f'extrap s2 diverged {a}', n, xd.get(a, 0))
    chk('extrap final rows', 50, sum(r['stage'] == 'final' for r in xrows))
    chk('extrap final diverged', 0, sum(r['diverged'] for r in xrows if r['stage'] == 'final'))
    cd = Counter(r['stage'] for r in crows if r.get('diverged'))
    cn = Counter(r['stage'] for r in crows)
    for st, (nd, nn) in {'base-tune': (0, 18), 'ft-s1': (7, 54), 'ft-s2': (0, 36), 'ft-final': (0, 10),
                         'sc-s1': (21, 81), 'sc-s2': (0, 36), 'sc-final': (0, 10)}.items():
        chk(f'CNN {st} diverged', nd, cd.get(st, 0)); chk(f'CNN {st} rows', nn, cn.get(st, 0))
    # picked recipes never had a diverged tuning run
    bad = 0
    for r in prows:
        if r['stage'] == 'final':
            for q in dv:
                if (q['width'], q['K'], q['arm'], q['opt'], q['lr']) == (r['width'], r['K'], r['arm'], r['opt'], r['lr']):
                    bad += 1
    chk('picked pointer recipe with a diverged tuning run', 0, bad)


# ----------------------------------------------------------------------------- extrapolation

def extrap(rows):
    head('T3.2 extrapolation')
    s1 = [r for r in rows if r['stage'] == 's1']
    by = defaultdict(dict)
    for r in s1:
        by[(r['cfg'], r['c'])][r['seed']] = r
        assert set(k for k in r if k.startswith('test')) == set()
    chk('extrap s1 (cfg, c) pairs', 64, len(by))
    tab = sorted(((sum(count(r[f'val_K{K}'], 2000) for r in d.values() for K in (1, 2, 3)), -d[100]['macs'], k)
                  for k, d in by.items()), reverse=True)
    ties = [k for tot, _, k in tab if tot == tab[0][0]]
    print(f'  stage-1 pick {tab[0][2]} (val {tab[0][0] / 180:.2f}%); tied at the top: {ties}')
    chk('extrap pick', "('mlp_12', 0)", str(tab[0][2]))
    # selection used only K <= 3: val fields
    for r in rows:
        if r['stage'] != 'final':
            assert not any(k.startswith('test_K') for k in r)
        assert abs(r['val'] - np.mean([r[f'val_K{K}'] for K in (1, 2, 3)])) < 1e-12 if 'val' in r else True
    print('  tuning rows hold val for K = 1-3 only; no test accuracy in any tuning row: yes')
    s2 = [r for r in rows if r['stage'] == 's2']
    order = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
    fin = defaultdict(dict)
    for r in rows:
        if r['stage'] == 'final':
            fin[r['arm']][r['seed']] = r
    for arm in sorted({r['arm'] for r in s2}):
        b = defaultdict(dict)
        for r in s2:
            if r['arm'] == arm:
                b[(r['opt'], r['lr'], r['steps'])][r['seed']] = sum(count(r[f'val_K{K}'], 2000) for K in (1, 2, 3))
        assert len(b) == 10 and all(len(d) == 3 for d in b.values())
        cand = sorted(((sum(d.values()), -k[2], -order.index(k[:2]), k) for k, d in b.items()), reverse=True)
        r0 = fin[arm][0]
        chk(f'extrap {arm} recipe', str(cand[0][3]), str((r0['opt'], r0['lr'], r0['steps'])))
    Ks = range(1, 7)
    rep = {'ex-loop': [100.00, 99.99, 99.98, 88.65, 82.96, 78.26], 'ex-loop-fixT': [99.99, 99.98, 99.91, 40.79, 32.11, 52.22],
           'ex-plain-same': [99.98, 99.82, 98.45, 15.11, 45.08, 30.18],
           'ex-plain-param': [99.99, 99.88, 98.91, 13.05, 45.10, 27.81],
           'ex-plain-flop': [99.78, 99.79, 98.02, 10.80, 47.07, 24.66]}
    sds = {'ex-loop': (4.53, 7.07, 6.44), 'ex-loop-fixT': (4.35, 2.66, 7.43), 'ex-plain-same': (3.59, 2.87, 4.29),
           'ex-plain-param': (2.82, 3.57, 3.78), 'ex-plain-flop': (2.98, 0.58, 2.39)}
    for arm, vals in rep.items():
        d = fin[arm]
        chk(f'extrap {arm} n', 10, len(d))
        for K, v in zip(Ks, vals):
            x = 100 * np.array([d[s][f'test_K{K}'] for s in range(10)])
            chk(f'extrap {arm} K{K}', v, x.mean(), 0.005)
            if K >= 4:
                chk(f'extrap {arm} K{K} sd', sds[arm][K - 4], x.std(ddof=1), 0.005)
    fx = [36.14, 0.00, 99.98, 1.56, 48.53, 29.03]
    for K, v in zip(Ks, fx):
        chk(f'extrap fixT-scored K{K}', v, 100 * np.mean([fin['ex-loop'][s][f'test_fixT_K{K}'] for s in range(10)]), 0.005)
    maj = [17.39, 17.30, 17.36, 17.54, 17.31, 17.30]
    for K, v in zip(Ks, maj):
        chk(f'extrap majority K{K}', v, 100 * np.mean([r[f'test_majority_K{K}'] for a in fin for r in fin[a].values()]), 0.005)
    def pdx(b, K):
        return ci([100 * (fin['ex-loop'][s][f'test_K{K}'] - fin[b][s][f'test_K{K}']) for s in range(10)])
    exp = {'ex-plain-param': [(75.60, 72.78, 78.46), (37.86, 32.57, 42.67), (50.46, 47.13, 53.78)],
           'ex-loop-fixT': [(47.86, 44.18, 52.08), (50.85, 45.25, 55.33), (26.04, 19.90, 32.66)],
           'ex-plain-same': [(73.55,), (37.88,), (48.08,)], 'ex-plain-flop': [(77.86,), (35.88,), (53.60,)]}
    for b, cells in exp.items():
        for K, e in zip((4, 5, 6), cells):
            c = pdx(b, K)
            chk_ci(f'extrap loop-{b} K{K}', c, e[0], *(e[1:] if len(e) > 1 else (None, None)), 10, None)
    chk_ci('extrap loop-param K3', pdx('ex-plain-param', 3), 1.07, 0.84, 1.35, 10, None)
    macs = [19968, 34560, 49152, 63744, 78336, 92928]
    for K, m in zip(Ks, macs):
        chk(f'extrap MACs K{K}', m, fin['ex-loop'][0][f'macs_K{K}'])
    allp = [100 * np.mean([fin[a][s][f'test_K{K}'] for s in range(10)]) for a in ('ex-plain-same', 'ex-plain-param', 'ex-plain-flop') for K in (4, 5, 6)]
    chk('plain nets K4-6 min', 10.8, min(allp), 0.05); chk('plain nets K4-6 max', 47.1, max(allp), 0.05)
    for a, (p, m, tm) in {'ex-loop': (27704, 34560, 6.636e10), 'ex-loop-fixT': (27704, 49152, 9.437e10),
                          'ex-plain-same': (20294, 19968, 1.534e11), 'ex-plain-param': (28614, 28160, 2.163e11),
                          'ex-plain-flop': (53574, 52736, 4.050e11)}.items():
        r = fin[a][0]
        chk(f'extrap cost {a} params', p, r['params']); chk(f'extrap cost {a} macs', m, r['macs'])
        chk(f'extrap cost {a} train', tm, r['train_macs'], 0.0005 * tm)
    # the training MACs of the extrapolation loop use the mean pass count of the training K (2)
    r = fin['ex-loop'][0]
    chk('extrap loop train MACs = 3 x mean MACs x 128 x steps', 3 * 34560 * 128 * r['steps'], r['train_macs'])
    # paired difference for seeds: per-seed listing (for the review)
    print('  ex-loop test K4/K5/K6 per seed: ' + '; '.join(
        f"s{s} {100 * fin['ex-loop'][s]['test_K4']:.1f}/{100 * fin['ex-loop'][s]['test_K5']:.1f}/{100 * fin['ex-loop'][s]['test_K6']:.1f}"
        for s in range(10)))


# ----------------------------------------------------------------------------- CNN

def cnn(rows):
    head('T3.3 CNN')
    bt = [r for r in rows if r['stage'] == 'base-tune']
    b = defaultdict(dict)
    for r in bt:
        b[(r['lr'], r['steps'])][r['seed']] = r['val']
    best = max(b.items(), key=lambda kv: (round(sum(kv[1].values()) * 359), -kv[0][1]))
    chk('CNN base recipe', "(0.1, 2000)", str(best[0])); chk('CNN base val', 97.68, 100 * np.mean(list(best[1].values())), 0.005)
    bf = {r['seed']: r for r in rows if r['stage'] == 'base-final'}
    x = 100 * np.array([bf[s]['test'] for s in range(5)])
    chk('CNN base test mean', 96.89, x.mean(), 0.005); chk('CNN base test sd', 1.38, x.std(ddof=1), 0.005)
    chk('CNN params', 7290, bf[0]['params']); chk('CNN MACs', 451744, bf[0]['macs'])
    # own count: 3x3 conv 1->16: 144+16; 3x 16->16: 2304+16; linear 16->10: 170
    chk('CNN params own formula', 7290, 160 + 3 * 2320 + 170)
    chk('CNN MACs own formula', 451744, 64 * (9 * 16 + 3 * 9 * 256) + 160)
    zs = [r for r in rows if r['stage'] == 'zs']
    cells = defaultdict(dict)
    for r in zs:
        cells[(r['variant'], r['i'], r['j'], r['T'])][r['seed']] = r
        assert abs(r['base_test'] - bf[r['seed']]['test']) < 1e-12
    n_h = Counter(); n = Counter(); drops = []; tests = []; fps = []
    for k, d in cells.items():
        c = ci([100 * (r['base_test'] - r['test']) for r in d.values()])
        h = c['mean'] >= 0.5 and c['lo'] > 0
        n[k[0]] += 1; n_h[k[0]] += h
        drops.append(c['mean']); tests += [100 * np.mean([r['test'] for r in d.values()])]
        fps.append(np.mean([r['fp_ratio'] for r in d.values()]))
    chk('CNN zs cells', 30, len(cells)); chk('CNN zs HURT rep', 12, n_h['rep']); chk('CNN zs HURT add', 12, n_h['add'])
    chk('CNN zs HURT lin', 6, n_h['lin'])
    chk('CNN zs min drop', 70.8, min(drops), 0.05); chk('CNN zs max drop', 88.4, max(drops), 0.05)
    chk('CNN zs min looped test', 8.5, min(tests), 0.05); chk('CNN zs max looped test', 26.1, max(tests), 0.05)
    chk('CNN fp min', 3.0, min(fps), 0.05); chk('CNN fp max', 21.3, max(fps), 0.05)
    for v, (sT, sF) in (('rep', (0.58, 0.24)), ('add', (0.82, 0.35))):
        ks = [k for k in cells if k[0] == v]
        dr = [np.mean([100 * (r['base_test'] - r['test']) for r in cells[k].values()]) for k in ks]
        chk(f'CNN Spearman(T, drop) {v}', sT, C.spearman([k[3] for k in ks], dr), 0.005)
        chk(f'CNN Spearman(fp, drop) {v}', sF, C.spearman([np.mean([r['fp_ratio'] for r in cells[k].values()]) for k in ks], dr), 0.005)
    # ft and sc
    for stage, a, bb, exp in (('ft', 'ft-loop', 'ft-noloop', (96.78, 1.31, 96.89, 1.38, (-0.11, -0.33, 0.00, 0, 'FAILS'))),
                              ('sc', 'sc-loop', 'sc-plain-param', (96.67, 1.13, 96.89, 1.38, (-0.22, -1.11, 0.83, 1, 'UNCLEAR')))):
        fin = defaultdict(dict)
        for r in rows:
            if r['stage'] == f'{stage}-final':
                fin[r['arm']][r['seed']] = r
        xa = 100 * np.array([fin[a][s]['test'] for s in range(5)]); xb = 100 * np.array([fin[bb][s]['test'] for s in range(5)])
        chk(f'CNN {stage} {a}', exp[0], xa.mean(), 0.005); chk(f'CNN {stage} {a} sd', exp[1], xa.std(ddof=1), 0.005)
        chk(f'CNN {stage} {bb}', exp[2], xb.mean(), 0.005); chk(f'CNN {stage} {bb} sd', exp[3], xb.std(ddof=1), 0.005)
        chk_ci(f'CNN {stage} diff', ci(list(xa - xb)), *exp[4], 5)
        print(f'  {stage}: per seed {a} {list(np.round(xa, 2))} vs {bb} {list(np.round(xb, 2))}; base {list(np.round(x, 2))}')
        s1 = [r for r in rows if r['stage'] == f'{stage}-s1']
        by = defaultdict(dict)
        for r in s1:
            by[r['cfg']][r['seed']] = round(r['val'] * 359)
        tab = sorted(((sum(d.values()), -fin[a][0]['macs'] if False else 0, c) for c, d in by.items()), reverse=True)
        print(f'  {stage} stage 1 top: ' + ', '.join(f'{c} {t / (3 * 359) * 100:.2f}' for t, _, c in tab[:4]))
        s2 = [r for r in rows if r['stage'] == f'{stage}-s2']
        for arm in (a, bb):
            b2 = defaultdict(dict)
            for r in s2:
                if r['arm'] == arm:
                    b2[(r['lr'], r['steps'])][r['seed']] = round(r['val'] * 359)
            cand = sorted(((sum(d.values()), -k[1], k) for k, d in b2.items()), reverse=True)
            ties = [c[2] for c in cand if c[0] == cand[0][0]]
            r0 = fin[arm][0]
            print(f'  {stage} stage 2 {arm}: pick {cand[0][2]} ({cand[0][0] / (3 * 359) * 100:.2f}), tied {ties}; final used {(r0["lr"], r0["steps"])}')
    # sc / ft stage-1 picks with cost tie-break
    s1 = [r for r in rows if r['stage'] == 'ft-s1']
    by = defaultdict(dict)
    for r in s1:
        by[r['cfg']][r['seed']] = r
    tab = sorted(((sum(round(r['val'] * 359) for r in d.values()), -list(d.values())[0]['macs'], c) for c, d in by.items()), reverse=True)
    chk('CNN ft pick', 'add_23_T2', tab[0][2]); chk('CNN ft pick val', 97.68, tab[0][0] / (3 * 359) * 100, 0.005)
    chk('CNN ft pick val equals base val', True, abs(tab[0][0] / (3 * 359) * 100 - 97.68) < 0.005)
    s1 = [r for r in rows if r['stage'] == 'sc-s1']
    by = defaultdict(dict)
    for r in s1:
        by[r['cfg']][r['seed']] = r
    tab = sorted(((sum(round(r['val'] * 359) for r in d.values()), -list(d.values())[0]['macs'], c) for c, d in by.items()), reverse=True)
    chk('CNN sc pick', 'rep_23_T2', tab[0][2]); chk('CNN sc pick val', 93.50, tab[0][0] / (3 * 359) * 100, 0.005)
    chk('CNN sc next best', 66.57, tab[1][0] / (3 * 359) * 100, 0.005)
    # costs
    fz = {r['arm']: r for r in rows if r['stage'] in ('ft-final', 'sc-final') and r['seed'] == 0}
    for a, (p, m, tm) in {'ft-noloop': (7290, 451744, 8.673e10), 'ft-loop': (7291, 746656, 1.434e11),
                          'sc-loop': (7290, 746656, 2.867e11), 'sc-plain-param': (7290, 451744, 1.735e11)}.items():
        r = fz[a]
        chk(f'CNN cost {a} params', p, r['params']); chk(f'CNN cost {a} macs', m, r['macs'])
        chk(f'CNN cost {a} train', tm, r['train_macs'], 0.0005 * tm)
    # do the ft-noloop finals equal the untouched bases on test?
    ft = {r['seed']: r for r in rows if r['stage'] == 'ft-final' and r['arm'] == 'ft-noloop'}
    same = sum(abs(ft[s]['test'] - bf[s]['test']) < 1e-12 for s in range(5))
    print(f'  ft-noloop final test equals the untouched base test in {same}/5 seeds; '
          f'val equal in {sum(abs(ft[s]["val"] - bf[s]["val"]) < 1e-12 for s in range(5))}/5')
    NOTES.append(f'CNN ft-noloop (lr 0.003 / 1000 steps) has test equal to the untouched base in {same}/5 seeds.')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    prows = vrec.builder('t3_pointer')
    arows = vrec.builder('t3_pointer_alt')
    frows = vrec.builder('t3_pointer_fresh')
    xrows = vrec.builder('t3_extrap')
    crows = vrec.builder('t3_cnn')
    checks_and_div(prows, arows, frows, xrows, crows)
    pointer_data_checks()
    _, picks2 = picks_pointer(prows)
    F = pointer(prows, picks2)
    fresh(frows, F)
    alt(arows, prows, F)
    matching()
    costs(F, prows)
    extrap(xrows)
    cnn(crows)
    head('SUMMARY')
    print(f'checks that agree: {N_OK}; mismatches: {len(MISMATCH)}')
    for m in MISMATCH:
        print('  MISMATCH', m)
    for n in NOTES:
        print('  NOTE', n)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
