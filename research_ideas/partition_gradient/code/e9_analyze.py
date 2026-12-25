"""E9 analysis: every number of RESULT_E9.md, from results/e9_*.jsonl (plus the E7b / E8a / E8b records read by the
checks). Read-only; recomputes the picks from the tuning rows and compares them with the recorded pick rows.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e9_analyze.py [--figure] > ../logs/e9_analyze.log
"""
import glob
import os
from collections import Counter, defaultdict

import numpy as np

import common as C
import e7b_lib as E
import e9_lib as L
import e9_run as R

PRED = {'HE9': {'digits10': 'WORKS', 'planted': 'FAILS', 'global': 'FAILS'},
        'HE10': {'digits10': 'UNCLEAR', 'planted': 'FAILS', 'global': 'FAILS'},
        'HE11': {'digits10': 'UNCLEAR', 'planted': 'UNCLEAR', 'global': 'UNCLEAR'}}
CHANCE = {'digits10': 0.1, 'planted': 0.5, 'global': 0.5}
B = {1 / 32: '1/32', 0.05: '0.05', 0.1: '0.1'}


def read_glob(pattern):
    rows = []
    for p in sorted(glob.glob(os.path.join(C.RESULTS, pattern))):
        rows += C.read_jsonl(os.path.basename(p)[:-6])
    return rows


def f3(x):
    return f'{x:.3f}'


def fci(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def word(m):
    return 'FAILS' if m.startswith('FAILS') else m


class Data:
    def __init__(self):
        self.ct = C.read_jsonl('e9_comp_tune')
        self.cf = C.read_jsonl('e9_comp_final')
        self.st = read_glob('e9_small_tune_*.jsonl')
        self.sf = read_glob('e9_small_final_*.jsonl')
        self.st_seed = [r for r in self.st if r['kind'] == 'tune_seed']
        self.arm = {}
        for r in self.cf:
            if r['kind'] == 'arm' and 'error' not in r:
                self.arm[(r['task'], r['beta'], r['acct'], r['lam'], r['arm'], r['b'], r['seed'])] = r
        self.net = {(r['task'], r['lam'], r['seed']): r for r in self.ct + self.cf if r['kind'] == 'net'}
        self.small = {}
        for r in self.sf:
            if r['kind'] == 'final' and 'error' not in r:
                self.small[(r['task'], r['small_kind'], r['width'], r['lr'], r['steps'], r['lam'], r['seed'])] = r
        self.cpick = {(r['task'], r['beta'], r['acct'], r['pick']): r for r in self.cf if r['kind'] == 'pick'}
        self.spick = {(r['task'], r['beta'], r['acct'], r['pick']): r for r in self.sf if r['kind'] == 'pick'}

    def comp_rows(self, task, beta, acct, cfg):
        return [self.arm[(task, beta, acct, cfg['lam'], cfg['arm'], cfg['b'], s)] for s in L.FINAL]

    def small_rows(self, task, cfg):
        k = cfg.get('small_kind', cfg.get('kind'))
        return [self.small[(task, k, cfg['width'], cfg['lr'], cfg['steps'], cfg['lam'], s)] for s in L.FINAL]


def tests(rows):
    return np.array([r['test'] for r in rows])


def diff(a, b):
    return C.paired_ci(list(100 * (tests(a) - tests(b))))


def ccfg(p):
    return f"(lam {p['lam']:g}, {p['arm']}, b{p['b']})"


def scfg(p):
    k = p.get('small_kind', p.get('kind'))
    return f"({k} w{p['width']}, lr {p['lr']:g}, {p['steps']} st, lam {p['lam']:g})"


# ----------------------------------------------------------------------------- sections

def sec_runs(d):
    print('## 1. Records, code identities, errors\n')
    for name, rows in (('e9_comp_tune', d.ct), ('e9_comp_final', d.cf), ('e9_small_tune_*', d.st),
                       ('e9_small_final_*', d.sf)):
        codes = Counter(r.get('code') for r in rows)
        kinds = Counter(r['kind'] for r in rows)
        nerr = sum('error' in r for r in rows)
        print(f'- {name}: {len(rows)} rows, kinds {dict(kinds)}, code identities {dict(codes)}, rows with error {nerr}')
    paths = R.CODE_PATHS
    print(f'- code identity of the current files: {C.code_identity(*paths)}')
    print()


def sec_checks(d):
    print('## 2. Built-in checks\n')
    # check 1
    print('### Check 1: lambda 0, seed-q, weights accounting = E8b q{b}-refit (ranks, bytes, val, test)\n')
    for beta in L.BETAS9:
        for b in L.BITS9:
            cells = []
            for task in L.TASKS:
                rr = [d.arm[(task, beta, 'weights', 0.0, 'seed-q', b, s)] for s in L.FINAL]
                ok = sum(r.get('check1_ranks') and r.get('check1_test') and r.get('check1_bytes')
                         and r.get('check1_val') for r in rr)
                cells.append(f'{task} {ok}/{len(rr)}')
            tag = ' (required)' if beta == 0.05 and b in (4, 8) else ' (extra)'
            print(f'- beta {B[beta]}, b {b}{tag}: ' + ', '.join(cells))
    tr = [r for r in d.ct if r['kind'] == 'arm' and r['lam'] == 0 and r['arm'] == 'seed-q' and r['acct'] == 'weights']
    ok = sum(r.get('check1_ranks') and r.get('check1_val') and r.get('check1_bytes') for r in tr)
    print(f'- extra, tuning seeds (ranks, bytes, val against e8b_tune): {ok}/{len(tr)}')
    # check 2
    print('\n### Check 2: dense test accuracy at every lambda = E8a and E7a (final seeds)\n')
    for task in L.TASKS:
        cells = []
        for lam in L.LAMS:
            rr = [d.net[(task, lam, s)] for s in L.FINAL]
            cells.append(f"lam {lam:g}: E8a {sum(r['check2_e8a'] for r in rr)}/10, E7a {sum(r['check2_e7a'] for r in rr)}/10")
        print(f'- {task}: ' + '; '.join(cells))
    tn = [r for r in d.ct if r['kind'] == 'net']
    print(f"- extra, dense val equals E8a: final seeds {sum(d.net[(t, l, s)]['check2_e8a_val'] for t in L.TASKS for l in L.LAMS for s in L.FINAL)}/120, "
          f"tuning seeds {sum(r['check2_e8a_val'] for r in tn)}/{len(tn)}")
    # check 3
    print('\n### Check 3: byte functions and budgets\n')
    log = os.path.join(os.path.dirname(C.RESULTS), 'logs', 'e9_test_bytes.log')
    if os.path.exists(log):
        lines = open(log).read().splitlines()
        npass = sum(l.startswith('PASS') for l in lines)
        nfail = sum(l.startswith('FAIL') for l in lines)
        print(f'- unit tests (logs/e9_test_bytes.log): {npass} PASS, {nfail} FAIL; last lines {lines[-2:]}')
    arms = [r for r in d.ct + d.cf if r['kind'] == 'arm' and 'error' not in r]
    over = max(r['bytes'] - r['budget'] for r in arms)
    print(f"- arm rows within budget: {sum(r['budget_ok'] for r in arms)}/{len(arms)}; max (bytes - budget) = {over}")
    for acct in L.ACCTS:
        rr = [r for r in arms if r['acct'] == acct]
        print(f"  - {acct}: leftover bytes mean {np.mean([r['leftover'] for r in rr]):.1f}, "
              f"min {min(r['leftover'] for r in rr)}, max {max(r['leftover'] for r in rr)}")
    sp = [p for p in d.spick.values()]
    print(f"- small-rival picks within budget: {sum(p['bytes'] <= p['budget'] for p in sp)}/{len(sp)}")
    # check 4
    print('\n### Check 4: small rival at lambda 0 = E7b small-dense / small-dense-q8 (weights accounting)\n')
    c4 = [r for r in d.sf if r['kind'] == 'final' and 'check4' in r]
    by = defaultdict(list)
    for r in c4:
        by[(r['task'], r['small_kind'], r['width'], r['lr'], r['steps'])].append(r['check4'])
    for k, v in sorted(by.items()):
        print(f'- final seeds, E7b pick at beta 0.05 {k}: val and test equal in {sum(v)}/{len(v)}')
    e7 = {}
    for r in C.read_jsonl('e7b_small'):
        if r.get('kind') == 'tune_seed':
            e7[(r['task'], 'small' if r['arm'] == 'small-dense' else 'small-q8', r['width'], r['lr'], r['steps'],
                r['seed'])] = r['val']
    n = ok = 0
    for r in d.st:
        if r['kind'] != 'tune_seed' or r['lam'] != 0:
            continue
        for kind, key in (('small', 'val_small'), ('small-q8', 'val_q8')):
            ref = e7.get((r['task'], kind, r['width'], r['lr'], r['steps'], r['seed']))
            if ref is not None:
                n += 1
                ok += ref == r[key]
    print(f'- extra, tuning seeds at lambda 0: my val equals E7b tune_seed val in {ok}/{n} (task, kind, width, lr, '
          f'steps, seed) cells that coincide')
    nest = [r for r in d.st if r['kind'] == 'nest_check']
    for r in nest:
        print(f"- nesting check with decay 1e-2 (planted seed 100, width 12, lr 0.03, 2000 steps): match {r['match']} "
              f"(fp32 {r['val_nested']} vs {r['val_separate']}; int8 {r['q8_nested']} vs {r['q8_separate']})")
    # pick audit
    print('\n### Pick audit: picks recomputed from the tuning rows equal the recorded pick rows\n')
    tun = [r for r in d.ct if r['kind'] == 'arm']
    rc = R.comp_picks(tun)
    agree = sum(all(p[k] == d.cpick[(p['task'], p['beta'], p['acct'], p['pick'])][k] for k in ('lam', 'arm', 'b'))
                for p in rc)
    print(f'- compression picks: {agree}/{len(rc)} agree')
    rs = R.small_picks(d.st_seed)
    agree = sum(all(p[k] == d.spick[(p['task'], p['beta'], p['acct'], p['pick'])][k]
                    for k in ('small_kind', 'width', 'lr', 'steps', 'lam')) for p in rs)
    print(f'- small-rival picks: {agree}/{len(rs)} agree')
    print()


def he_compare(d, task, beta, acct, which):
    """Returns (label A, cfg A, rows A, label B, cfg B, rows B) for one hypothesis cell."""
    if which == 'HE9':
        pa = d.cpick[(task, beta, acct, 'best')]
        pb = d.spick[(task, beta, acct, 'best')]
        return ccfg(pa), pa, d.comp_rows(task, beta, acct, pa), scfg(pb), pb, d.small_rows(task, pb)
    if which == 'HE10':
        pa = d.cpick[(task, beta, acct, 'best_seed')]
        pb = d.cpick[(task, beta, acct, 'best_noseed')]
        return ccfg(pa), pa, d.comp_rows(task, beta, acct, pa), ccfg(pb), pb, d.comp_rows(task, beta, acct, pb)
    if which == 'HE11':
        pa = d.spick[(task, beta, acct, 'best')]
        pb = d.spick[(task, beta, acct, 'best_lam0')]
        return scfg(pa), pa, d.small_rows(task, pa), scfg(pb), pb, d.small_rows(task, pb)
    raise ValueError(which)


def near_tie_lines(d, task, beta, acct, which, pa, pb, ra, rb):
    """For each side whose pick is a near tie on val: the runner-up, its mean test, and the difference with it."""
    out = []
    fam = {'HE9': ('comp', 'small'), 'HE10': ('comp', 'comp'), 'HE11': ('small', 'small')}[which]
    for side, (p, fm, other_rows) in enumerate(((pa, fam[0], rb), (pb, fam[1], ra))):
        if not p['near_tie']:
            continue
        ru = p['runner']
        if fm == 'comp':
            rr = d.comp_rows(task, beta, acct, ru)
            lab = ccfg(ru)
        else:
            rr = d.small_rows(task, ru)
            lab = scfg(ru)
        ci = diff(rr, other_rows) if side == 0 else diff(other_rows, rr)
        out.append(f"near tie on {'A' if side == 0 else 'B'}: runner-up {lab} val {ru['mean_val']:.4f} "
                   f"(gap {p['gap_pts']:.3f} pts), test {f3(tests(rr).mean())}; difference with it {fci(ci)} "
                   f"{L.mark(ci)}")
    return out


def sec_he(d, which, beta, acct, primary):
    rows_out = []
    for task in L.TASKS:
        la, pa, ra, lb, pb, rb = he_compare(d, task, beta, acct, which)
        ci = diff(ra, rb)
        m = L.mark(ci)
        pred = PRED[which][task]
        met = 'yes' if word(m) == pred else 'no'
        rows_out.append((task, la, f3(tests(ra).mean()), lb, f3(tests(rb).mean()), fci(ci), m, pred, met,
                         near_tie_lines(d, task, beta, acct, which, pa, pb, ra, rb)))
    print(f'| task | A (val pick) | A test | B (val pick) | B test | A - B | mark | predicted | met |')
    print('|---|---|---|---|---|---|---|---|---|')
    for t, la, ta, lb, tb, c, m, p, met, _ in rows_out:
        print(f'| {t} | {la} | {ta} | {lb} | {tb} | {c} | **{m}** | {p} | {met} |')
    for t, *_, nt in rows_out:
        for line in nt:
            print(f'- {t}: {line}')
    print()


def sec_primary(d):
    print('## 3. Pre-registered hypotheses (all-bytes accounting, beta 0.05, test, final seeds 0-9)\n')
    print('### HE9 (primary): best compression pipeline - best small rival\n')
    sec_he(d, 'HE9', 0.05, 'all', True)
    print('### HE10: best seed-using pipeline - best no-seed pipeline\n')
    sec_he(d, 'HE10', 0.05, 'all', True)
    print('### HE11: best small rival (lambda searched) - best small rival at lambda 0\n')
    sec_he(d, 'HE11', 0.05, 'all', True)


def sec_secondary(d):
    print('## 4. Secondary (pre-registered as secondary) and exploratory\n')
    print('### 4.1 HE9 and HE10 at the other cells (secondary); HE11 at the other cells (exploratory)\n')
    for which in ('HE9', 'HE10', 'HE11'):
        print(f'#### {which}\n')
        print('| accounting | beta | task | A | A test | B | B test | A - B | mark |')
        print('|---|---|---|---|---|---|---|---|---|')
        notes = []
        for acct in L.ACCTS:
            for beta in L.BETAS9:
                if acct == 'all' and beta == 0.05:
                    continue
                for task in L.TASKS:
                    la, pa, ra, lb, pb, rb = he_compare(d, task, beta, acct, which)
                    ci = diff(ra, rb)
                    print(f'| {acct} | {B[beta]} | {task} | {la} | {f3(tests(ra).mean())} | {lb} | '
                          f'{f3(tests(rb).mean())} | {fci(ci)} | {L.mark(ci)} |')
                    for line in near_tie_lines(d, task, beta, acct, which, pa, pb, ra, rb):
                        notes.append(f'- {acct} {B[beta]} {task}: {line}')
        print()
        for n in notes:
            print(n)
        print()


def sec_picks(d):
    print('### 4.2 Picks per cell (val, tuning seeds 100-102; mean val; near tie = runner-up within 0.1 points)\n')
    print('| accounting | beta | task | pick | configuration | mean val | runner-up | gap (pts) |')
    print('|---|---|---|---|---|---|---|---|')
    for acct in L.ACCTS:
        for beta in L.BETAS9:
            for task in L.TASKS:
                for name in R.COMP_PICKS:
                    p = d.cpick[(task, beta, acct, name)]
                    ru = p['runner']
                    print(f"| {acct} | {B[beta]} | {task} | comp {name} | {ccfg(p)} | {p['mean_val']:.4f} | "
                          f"{ccfg(ru) if ru else '-'} | {p['gap_pts']:.3f}{' NEAR' if p['near_tie'] else ''} |")
                for name in R.SMALL_PICKS:
                    p = d.spick[(task, beta, acct, name)]
                    ru = p['runner']
                    print(f"| {acct} | {B[beta]} | {task} | small {name} | {scfg(p)} | {p['mean_val']:.4f} | "
                          f"{scfg(ru) if ru else '-'} | {p['gap_pts']:.3f}{' NEAR' if p['near_tie'] else ''} |")
    print()
    # summary counts
    cp = list(d.cpick.values())
    sp = list(d.spick.values())
    print(f"- near ties: compression {sum(p['near_tie'] for p in cp)}/{len(cp)} picks, small {sum(p['near_tie'] for p in sp)}/{len(sp)}")
    for name in ('best', 'best_seed', 'best_noseed'):
        cnt = Counter((p['lam'], p['arm'], p['b']) for p in cp if p['pick'] == name)
        print(f'- comp {name}: (lam, arm, b) counts over 18 cells {dict(cnt)}')
    cnt = Counter(p['lam'] for p in cp if p['pick'] == 'best')
    print(f'- comp best: lambda counts {dict(cnt)}')
    for name in ('best', 'best_lam0'):
        cnt = Counter((p['small_kind'], p['lam']) for p in sp if p['pick'] == name)
        print(f'- small {name}: (kind, lam) counts over 18 cells {dict(cnt)}')
    edge = [p for p in sp if p['pick'] == 'best' and p['steps'] == 8000]
    print(f"- small best at the steps-grid maximum 8000: {len(edge)}/18; at lr 0.01 and 8000 steps (corner): "
          f"{sum(p['lr'] == 0.01 for p in edge)}")
    print(f"- small best at lambda 3e-2 (decay-grid maximum): {sum(p['lam'] == 3e-2 for p in sp if p['pick'] == 'best')}/18; "
          f"comp best at lambda 3e-2: {sum(p['lam'] == 3e-2 for p in cp if p['pick'] == 'best')}/18")
    print()


def sec_dense(d):
    print('### 4.3 Dense 5 x 64 net per lambda (final seeds; test mean, val mean, collapsed = test < chance + 0.10)\n')
    print('| task | lambda | a_T | dense test | dense val | collapsed | non-finite |')
    print('|---|---|---|---|---|---|---|')
    for task in L.TASKS:
        for lam in L.LAMS:
            rr = [d.net[(task, lam, s)] for s in L.FINAL]
            col = [s for s in L.FINAL if d.net[(task, lam, s)]['test'] < CHANCE[task] + 0.10]
            print(f"| {task} | {lam:g} | {rr[0]['a_T']:.3g} | {f3(np.mean([r['test'] for r in rr]))} | "
                  f"{f3(np.mean([r['val'] for r in rr]))} | {len(col)} {col if col else ''} | "
                  f"{sum(not r['finite'] for r in rr)} |")
    tc = [s for t in L.TASKS for l in L.LAMS for s in L.TUNE
          if d.net[(t, l, s)]['val'] < CHANCE[t] + 0.10]
    tcl = [(t, l, s) for t in L.TASKS for l in L.LAMS for s in L.TUNE if d.net[(t, l, s)]['val'] < CHANCE[t] + 0.10]
    print(f'\n- tuning nets collapsed on val: {len(tc)} {tcl}')
    print()


def sec_every(d):
    print('### 4.4 Every pipeline at its own best configuration (descriptive; mean test, final seeds)\n')
    print('Compression arms at their own best (lambda, b); small / small-q8 at their own best (lr, steps, lambda).\n')
    for acct in L.ACCTS:
        print(f'#### accounting {acct}\n')
        print('| task | beta | W-q | seed-q | seedA-q | small | small-q8 | dense (lam 0) |')
        print('|---|---|---|---|---|---|---|---|')
        for task in L.TASKS:
            for beta in L.BETAS9:
                cells = []
                for a in L.ARMS:
                    p = d.cpick[(task, beta, acct, f'best_{a}')]
                    cells.append(f"{f3(tests(d.comp_rows(task, beta, acct, p)).mean())} ({p['lam']:g}, b{p['b']})")
                for k in L.KINDS:
                    p = d.spick[(task, beta, acct, f'best_{k}')]
                    cells.append(f"{f3(tests(d.small_rows(task, p)).mean())} (w{p['width']}, {p['lr']:g}, "
                                 f"{p['steps']}, {p['lam']:g})")
                dense = np.mean([d.net[(task, 0.0, s)]['test'] for s in L.FINAL])
                print(f'| {task} | {B[beta]} | ' + ' | '.join(cells) + f' | {f3(dense)} |')
        print()


def sec_lambda_table(d):
    print('### 4.5 Exploratory: each arm at each lambda (its best b on val), all-bytes, beta 0.05, mean test\n')
    print('| task | lambda | W-q | seed-q | seedA-q |')
    print('|---|---|---|---|---|')
    for task in L.TASKS:
        tun = [r for r in d.ct if r['kind'] == 'arm' and r['task'] == task]
        cands = R.comp_candidates(tun, task, 0.05, 'all')
        for lam in L.LAMS:
            cells = []
            for a in L.ARMS:
                p = L.rank_configs([c for c in cands if c['arm'] == a and c['lam'] == lam])[0]
                cells.append(f"{f3(tests(d.comp_rows(task, 0.05, 'all', p)).mean())} (b{p['b']}, val {p['mean_val']:.3f})")
            print(f'| {task} | {lam:g} | ' + ' | '.join(cells) + ' |')
    print()
    print('Small rival (fp32, own best lr and steps on val at each lambda), all-bytes, beta 0.05: mean val over '
          'tuning seeds only (final seeds were trained only for picked configurations)\n')
    print('| task | lambda | small (val) | small-q8 (val) |')
    print('|---|---|---|---|')
    for task in L.TASKS:
        cands = R.small_candidates(d.st_seed, task, 0.05, 'all')
        for lam in L.LAMS:
            cells = []
            for k in L.KINDS:
                p = L.rank_configs([c for c in cands if c['kind'] == k and c['lam'] == lam])[0]
                cells.append(f"{p['mean_val']:.4f} (w{p['width']}, {p['lr']:g}, {p['steps']})")
            print(f'| {task} | {lam:g} | ' + ' | '.join(cells) + ' |')
    print()


def sec_extra(d):
    print('### 4.6 Exploratory: picked pipelines against the dense 5 x 64 net at lambda 0 and against E8b / E7b\n')
    for acct in L.ACCTS:
        for task in L.TASKS:
            p = d.cpick[(task, 0.05, acct, 'best')]
            ra = d.comp_rows(task, 0.05, acct, p)
            dense = [d.net[(task, 0.0, s)] for s in L.FINAL]
            ci = diff(ra, dense)
            pb = d.spick[(task, 0.05, acct, 'best')]
            ci2 = diff(d.small_rows(task, pb), dense)
            print(f'- {acct}, beta 0.05, {task}: best compression - dense(lam 0) {fci(ci)}; best small rival - '
                  f'dense(lam 0) {fci(ci2)}')
    # weights accounting: against E8b's HE8 (E8b arm picked on val among E8b arms) and E7b small-dense
    e8b = {}
    for r in C.read_jsonl('e8b_final'):
        if r.get('kind') == 'arm' and r['mode'] == 'weights' and r['beta'] == 0.05:
            e8b[(r['task'], r['arm'], r['seed'])] = r['test']
    picks8 = {r['task']: r for r in C.read_jsonl('e8b_final') if r.get('kind') == 'pick' and r['mode'] == 'weights'
              and r['beta'] == 0.05}
    for task in L.TASKS:
        p = d.cpick[(task, 0.05, 'weights', 'best')]
        ra = d.comp_rows(task, 0.05, 'weights', p)
        arm8 = picks8[task]['he8_best']
        rb = [{'test': e8b[(task, arm8, s)]} for s in L.FINAL]
        print(f'- weights, beta 0.05, {task}: E9 best compression {ccfg(p)} - E8b HE8 pick {arm8} (lambda 0): '
              f'{fci(diff(ra, rb))}')
    print()


def sec_near_ties(d):
    print('### 4.7 Every near-tie pick (runner-up within 0.1 points of mean val): pick and runner-up on test\n')
    print('| accounting | beta | task | pick | configuration (test) | runner-up (test) | gap (pts) | pick - runner-up |')
    print('|---|---|---|---|---|---|---|---|')
    n = 0
    for acct in L.ACCTS:
        for beta in L.BETAS9:
            for task in L.TASKS:
                for name in R.COMP_PICKS:
                    p = d.cpick[(task, beta, acct, name)]
                    if not p['near_tie']:
                        continue
                    ra, rb = d.comp_rows(task, beta, acct, p), d.comp_rows(task, beta, acct, p['runner'])
                    n += 1
                    print(f"| {acct} | {B[beta]} | {task} | comp {name} | {ccfg(p)} ({f3(tests(ra).mean())}) | "
                          f"{ccfg(p['runner'])} ({f3(tests(rb).mean())}) | {p['gap_pts']:.3f} | {fci(diff(ra, rb))} |")
                for name in R.SMALL_PICKS:
                    p = d.spick[(task, beta, acct, name)]
                    if not p['near_tie']:
                        continue
                    ra, rb = d.small_rows(task, p), d.small_rows(task, p['runner'])
                    n += 1
                    print(f"| {acct} | {B[beta]} | {task} | small {name} | {scfg(p)} ({f3(tests(ra).mean())}) | "
                          f"{scfg(p['runner'])} ({f3(tests(rb).mean())}) | {p['gap_pts']:.3f} | {fci(diff(ra, rb))} |")
    print(f'\n- near-tie picks listed: {n}\n')


def sec_tallies(d):
    print('### 4.8 Tallies used in the RESULT text (all 18 accounting x beta x task cells)\n')
    cells = [(a, b, t) for a in L.ACCTS for b in L.BETAS9 for t in L.TASKS]
    fam = {'HE9': ('comp', 'small'), 'HE10': ('comp', 'comp'), 'HE11': ('small', 'small')}
    for which in ('HE9', 'HE10', 'HE11'):
        by_task = defaultdict(Counter)
        changes = []
        for acct, beta, task in cells:
            la, pa, ra, lb, pb, rb = he_compare(d, task, beta, acct, which)
            m = L.mark(diff(ra, rb))
            by_task[task][m] += 1
            for side, p in ((0, pa), (1, pb)):
                if not p['near_tie']:
                    continue
                fm = fam[which][side]
                rr = d.comp_rows(task, beta, acct, p['runner']) if fm == 'comp' else d.small_rows(task, p['runner'])
                m2 = L.mark(diff(rr, rb) if side == 0 else diff(ra, rr))
                if word(m2) != word(m):
                    changes.append(f"{acct} {B[beta]} {task} side {'AB'[side]}: {m} -> {m2}")
        tot = sum(by_task.values(), Counter())
        print(f'- {which} marks: total {dict(tot)}; by task ' + '; '.join(f'{t} {dict(c)}' for t, c in by_task.items()))
        same = sum(1 for acct, beta, task in cells if which == 'HE11' and all(
            d.spick[(task, beta, acct, 'best')][k] == d.spick[(task, beta, acct, 'best_lam0')][k]
            for k in ('small_kind', 'width', 'lr', 'steps', 'lam')))
        if which == 'HE11':
            print(f'  - cells where the lambda-searched pick is the lambda-0 pick: {same}')
        print(f'  - near-tie runner-ups that change the mark word: {len(changes)} {changes}')
    cp = [d.cpick[(t, b, a, 'best')] for a, b, t in cells]
    print(f"- comp best arms {dict(Counter(p['arm'] for p in cp))}; bits {dict(Counter(p['b'] for p in cp))}; "
          f"lambda>0 by task {dict(Counter(p['task'] for p in cp if p['lam'] > 0))}")
    cs = [d.cpick[(t, b, a, 'best_seed')] for a, b, t in cells]
    print(f"- comp best_seed: seedA-q with lambda>0 by task {dict(Counter(p['task'] for p in cs if p['arm'] == 'seedA-q' and p['lam'] > 0))}; "
          f"seed-q at lambda 0: {sum(p['arm'] == 'seed-q' and p['lam'] == 0 for p in cs)}")
    sp = [d.spick[(t, b, a, 'best')] for a, b, t in cells]
    print(f"- small best (kind, lambda) by task: " + '; '.join(
        f"{t} {dict(Counter((p['small_kind'], p['lam']) for p in sp if p['task'] == t))}" for t in L.TASKS))
    # primary-cell tie and rank details
    for task in L.TASKS:
        p = d.cpick[(task, 0.05, 'all', 'best')]
        ru = p['runner']
        print(f"- all 0.05 {task}: comp best {ccfg(p)} count {p['count']} mean bytes (tuning) {p['mean_bytes']}; "
              f"runner-up {ccfg(ru)} count {ru['count']} mean bytes {ru['mean_bytes']}")
        q = d.spick[(task, 0.05, 'all', 'best')]
        print(f"  rival best {scfg(q)} count {q['count']}; unused bytes {q['budget'] - q['bytes']} of {q['budget']}")
    pa, pb = d.cpick[('digits10', 0.05, 'all', 'best_seed')], d.cpick[('digits10', 0.05, 'all', 'best_noseed')]
    ra, rb = d.comp_rows('digits10', 0.05, 'all', pa), d.comp_rows('digits10', 0.05, 'all', pb)
    print(f"- HE10 digits10 primary: per-seed ranks equal in {sum(x['ranks'] == y['ranks'] for x, y in zip(ra, rb))}/10")
    # tuning-seed val vs final-seed val of the global primary picks
    for fm, key in (('comp', 'best'), ('small', 'best')):
        if fm == 'comp':
            p = d.cpick[('global', 0.05, 'all', key)]
            rr = d.comp_rows('global', 0.05, 'all', p)
            lab = ccfg(p)
        else:
            p = d.spick[('global', 0.05, 'all', key)]
            rr = d.small_rows('global', p)
            lab = scfg(p)
        print(f"- global all 0.05 {fm} pick {lab}: tuning mean val {p['mean_val']:.4f} (count {p['count']}), final mean "
              f"val {np.mean([r['val'] for r in rr]):.4f}, final mean test {tests(rr).mean():.4f}")
    print()


def sec_costs(d):
    print('## 5. Costs of every picked configuration (final seeds; bytes in both accountings)\n')
    print('| accounting | beta | task | pick | configuration | bytes all (mean) | bytes weights (mean) | budget | '
          'mean ranks per layer / width | steps |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for acct in L.ACCTS:
        for beta in L.BETAS9:
            for task in L.TASKS:
                eta, steps, _ = R.picked_recipes()[task]
                for name in ('best', 'best_seed', 'best_noseed'):
                    p = d.cpick[(task, beta, acct, name)]
                    rr = d.comp_rows(task, beta, acct, p)
                    mr = np.mean([r['ranks'] for r in rr], axis=0)
                    print(f"| {acct} | {B[beta]} | {task} | comp {name} | {ccfg(p)} | "
                          f"{np.mean([r['bytes_all'] for r in rr]):.1f} | {np.mean([r['bytes_weights'] for r in rr]):.1f} | "
                          f"{rr[0]['budget']} | {', '.join(f'{x:.1f}' for x in mr)} | {steps} (base net) |")
                for name in ('best', 'best_lam0'):
                    p = d.spick[(task, beta, acct, name)]
                    rr = d.small_rows(task, p)
                    print(f"| {acct} | {B[beta]} | {task} | small {name} | {scfg(p)} | {rr[0]['bytes_all']} | "
                          f"{rr[0]['bytes_weights']} | {p['budget']} | width {p['width']} ({rr[0]['params']} params) | "
                          f"{p['steps']} |")
    print()
    # widths
    print('Widths of the small rivals (largest equal width that fits):\n')
    print('| task | beta | small all | small weights | small-q8 all | small-q8 weights |')
    print('|---|---|---|---|---|---|')
    for task in L.TASKS:
        d_in, n_out = L.task_info(task)
        for beta in L.BETAS9:
            bud = E.budget_bytes(L.base_shapes(task), beta)
            cells = []
            for kind in L.KINDS:
                for acct in L.ACCTS:
                    w = L.small_width(d_in, n_out, bud, kind, acct)
                    cells.append(f'{w} ({L.small_bytes(d_in, n_out, w, kind, acct)} / {bud})')
            print(f'| {task} | {B[beta]} | ' + ' | '.join(cells) + ' |')
    print()
    tr = [r for r in d.st if r['kind'] == 'tune_run']
    fr = [r for r in d.sf if r['kind'] == 'final']
    print(f"- small-rival tuning runs: {len(tr)} runs of 8000 steps, {sum(r['secs'] for r in tr) / 60:.1f} CPU-minutes")
    nfin = len({(r['task'], r['width'], r['lr'], r['steps'], r['lam'], r['seed']) for r in fr})
    print(f"- small-rival final runs: {nfin} trainings ({len(fr)} rows), "
          f"{sum(r['secs'] for r in {(r['task'], r['width'], r['lr'], r['steps'], r['lam'], r['seed']): r for r in fr}.values()) / 60:.1f} CPU-minutes")
    nets = [r for r in d.ct + d.cf if r['kind'] == 'net']
    print(f"- base nets: {len(nets)}, training {sum(r['train_s'] for r in nets) / 60:.1f} CPU-minutes")
    arms = [r for r in d.ct + d.cf if r['kind'] == 'arm']
    print(f"- compression rows: {len(arms)}, median {np.median([r['secs'] for r in arms]):.3f} s per row")
    print()


def sec_failures(d):
    print('## 6. Divergences and failures\n')
    nets = [r for r in d.ct + d.cf if r['kind'] == 'net']
    print(f"- base nets non-finite: {sum(not r['finite'] for r in nets)}/{len(nets)}")
    tr = [r for r in d.st if r['kind'] == 'tune_run']
    nf = [(r['task'], r['width'], r['lr'], r['lam'], r['seed']) for r in tr if not r['finite']]
    print(f'- small-rival tuning runs non-finite: {len(nf)}/{len(tr)}')
    by = Counter((t, lr, lam) for t, w, lr, lam, s in nf)
    print(f'  - by (task, lr, lam): {dict(by)}')
    fr = [r for r in d.sf if r['kind'] == 'final']
    print(f"- small-rival final rows non-finite: {sum(not r['finite'] for r in fr)}/{len(fr)}")
    col = [(r['task'], r['small_kind'], r['width'], r['lr'], r['steps'], r['lam'], r['seed'], round(r['test'], 3))
           for r in fr if r['test'] < CHANCE[r['task']] + 0.10]
    print(f'- small-rival final rows collapsed (test < chance + 0.10): {len(col)} {col}')
    errs = [r for r in d.ct + d.cf + d.st + d.sf if 'error' in r]
    print(f'- rows with an error field: {len(errs)}')
    for r in errs[:20]:
        print(f"  - {r['kind']} {r.get('task')} {r.get('error')}")
    print()


def figure(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir = os.path.join(os.path.dirname(C.RESULTS), 'figures')
    rows = []
    for acct in L.ACCTS:
        for task in L.TASKS:
            for beta in L.BETAS9:
                for name, fam in (('best', 'comp'), ('best_seed', 'comp'), ('best_noseed', 'comp'),
                                  ('best', 'small')):
                    if fam == 'comp':
                        p = d.cpick[(task, beta, acct, name)]
                        t = tests(d.comp_rows(task, beta, acct, p))
                        lab = {'best': 'best compression', 'best_seed': 'best seed-using',
                               'best_noseed': 'best no-seed (W-q)'}[name]
                        cfg = ccfg(p)
                    else:
                        p = d.spick[(task, beta, acct, name)]
                        t = tests(d.small_rows(task, p))
                        lab = 'best small rival'
                        cfg = scfg(p)
                    rows.append(dict(acct=acct, task=task, beta=beta, series=lab, config=cfg, mean_test=float(t.mean()),
                                     sd_test=float(t.std(ddof=1))))
    import csv
    with open(os.path.join(figdir, 'e9_picked_vs_beta.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    colors = {'best compression': '#1f77b4', 'best seed-using': '#2ca02c', 'best no-seed (W-q)': '#9467bd',
              'best small rival': '#d62728'}
    for i, acct in enumerate(L.ACCTS):
        for j, task in enumerate(L.TASKS):
            ax = axs[i, j]
            for lab, col in colors.items():
                rr = [r for r in rows if r['acct'] == acct and r['task'] == task and r['series'] == lab]
                xs = [L.BETAS9.index(r['beta']) for r in rr]
                if lab == 'best compression':  # always equals one of the two restricted picks: hollow, larger
                    ax.plot(xs, [r['mean_test'] for r in rr], marker='o', markersize=12, markerfacecolor='none',
                            markeredgewidth=1.5, color=col, linestyle=':', label=lab)
                    continue
                ax.errorbar(xs, [r['mean_test'] for r in rr], yerr=[r['sd_test'] for r in rr],
                            marker='o', color=col, label=lab, capsize=3,
                            linestyle='--' if lab == 'best small rival' else '-')
            ax.set_xticks(range(len(L.BETAS9)))
            ax.set_xticklabels(['1/32', '0.05', '0.1'])
            ax.set_title(f'{task}, {acct}-bytes accounting' if acct == 'all' else f'{task}, weights accounting')
            ax.set_ylabel('test accuracy (mean, sd over 10 seeds)')
            ax.set_xlabel('beta (budget fraction)')
            ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'e9_picked_vs_beta.png'), dpi=120)
    print('figure: figures/e9_picked_vs_beta.png, data figures/e9_picked_vs_beta.csv')


def main(argc: int, *argv: str) -> int:
    d = Data()
    print('# E9 analysis (code/e9_analyze.py)\n')
    sec_runs(d)
    sec_checks(d)
    sec_primary(d)
    sec_secondary(d)
    sec_picks(d)
    sec_dense(d)
    sec_every(d)
    sec_lambda_table(d)
    sec_extra(d)
    sec_near_ties(d)
    sec_tallies(d)
    sec_costs(d)
    sec_failures(d)
    if '--figure' in argv:
        figure(d)
    print('ANALYZE EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
