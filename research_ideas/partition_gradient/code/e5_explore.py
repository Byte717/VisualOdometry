"""E5 exploratory follow-ups (NOT pre-registered; written after reading the E5 main results).

Reuses e5_training.train unchanged; variants are made by temporarily overriding module constants /
functions of e5_training inside this process only (e5_training.py itself is not edited).

Part A  more seeds for E5a: arms plain_tmg, plain_full, gate, scale, randgate at the LRs / p_off chosen in
        the main study (no re-tuning), fresh seeds 10-29 (new data splits, inits and batch orders).
Part B  E5c follow-ups:
        stop_equal  plain training on train-minus-guide for round((1 - s) * T) steps, s = the main
                    study's tuning-seed mean saving of `freeze` (a uniform "all layers stop together"
                    control with the same saving as freeze; the pre-registered bottom-up control was
                    degenerate at s ~ 0.9)
        freeze0     E5c with threshold 0 instead of 10% of peak: freeze a layer once its 100-step
                    windowed usefulness is negative (its own movement made the guide loss worse)
Part C  compression during training (idea 2 applied with E5b's usefulness, add step disabled):
        prune_low   every 300 steps remove 4 neurons from the LOWEST-usefulness hidden layer
        prune_high  ... from the HIGHEST-usefulness hidden layer
        prune_rand  ... from a random hidden layer
        small_fixed a fixed uniform net 4 x [39] (156 hidden neurons = 192 - 9 * 4) trained from scratch
        Removal = E5b's remove_neurons (least |w_out| * mean activation, mean replacement).
Parts B and C: LR picked per arm from {0.01, 0.03, 0.1} on val with tuning seeds 100-102; final seeds 0-9.
plain_tmg is re-run on seeds 0-9 here as a determinism check against the main study.

v2 (after review E5_r1): e5_training now computes usefulness with an exact line integral (see its docstring),
so every usefulness-driven arm here (freeze0, prune_low, prune_high) and the stop_equal saving target change.
The whole script was re-run under the new code identity. The v1 rows are in results/e5_explore_superseded_v1.jsonl
and the v1 file in code/superseded_v1/e5_explore.py. stop_equal and freeze0 are also compared with the new
exploratory top-down fixed schedule `freeze_td` of the main study.

Usage: e5_explore.py run <task> | report
"""
import contextlib
import os

import numpy as np

import common as C
import e5_training as E

NAME = 'e5_explore'
CODE_PATHS = [os.path.abspath(__file__), os.path.abspath(E.__file__), C.__file__]
SEEDS_A = list(range(10, 30))
ARMS_A = ['plain_tmg', 'plain_full', 'gate', 'scale', 'randgate']
ARMS_BC = ['stop_equal', 'freeze0', 'prune_low', 'prune_high', 'prune_rand', 'small_fixed']
BASE_ARM = {'stop_equal': 'plain_tmg', 'freeze0': 'freeze', 'prune_low': 'realloc', 'prune_high': 'realloc_inv',
            'prune_rand': 'realloc_rand', 'small_fixed': 'plain_tmg'}


@contextlib.contextmanager
def variant(arm):
    saved = dict(FREEZE_FRAC=E.FREEZE_FRAC, WIDTHS=E.WIDTHS, add_neurons=E.add_neurons)
    try:
        if arm == 'freeze0':
            E.FREEZE_FRAC = 0.0
        if arm.startswith('prune_'):
            E.add_neurons = lambda *a, **k: None
        if arm == 'small_fixed':
            E.WIDTHS = [39, 39, 39, 39]
        yield
    finally:
        E.FREEZE_FRAC, E.WIDTHS, E.add_neurons = saved['FREEZE_FRAC'], saved['WIDTHS'], saved['add_neurons']


def main_choices(task):
    rows = C.read_jsonl(E.NAME)
    code = C.code_identity(*E.CODE_PATHS)
    return E._choices(rows, code, task)


def _rows():
    try:
        return C.read_jsonl(NAME)
    except FileNotFoundError:
        return []


def run(task):
    rec = C.Recorder(NAME, CODE_PATHS)
    code = rec.code
    rows = _rows()
    ch = main_choices(task)
    T = ch['plain_tmg']['steps']
    s_target = ch['freeze_fixed']['extra']['target_saving']
    stop_steps = int(round((1 - s_target) * T / E.EVERY) * E.EVERY)

    def one(kind, arm, seed, lr, steps, extra, read_test):
        if E._done(rows, code, kind, task, arm, seed, lr):
            return
        with variant(arm):
            r = E.train(task, BASE_ARM.get(arm, arm), seed, lr, steps, extra, read_test=read_test)
        row = dict(kind=kind, task=task, arm=arm, seed=seed, lr=lr, steps=steps, extra=extra, **r)
        rec.write(**row)
        rows.append(dict(row, code=code))
        print(f'{kind} {task} {arm:12s} seed {seed} lr {lr:<5} val {r["val_acc"]:.4f}'
              + (f' test {r["test_acc"]:.4f}' if read_test else '') + f' ({r["sec"]}s)', flush=True)

    # Part A: more seeds, main-study choices
    for s in SEEDS_A:
        for arm in ARMS_A:
            c = ch[arm]
            one('final', arm, s, c['lr'], c['steps'], c.get('extra'), True)
    # Parts B, C: tune LR, then final seeds 0-9
    steps_of = {a: (stop_steps if a == 'stop_equal' else T) for a in ARMS_BC}
    pick = {}
    for arm in ARMS_BC:
        for lr in E.LRS:
            for s in E.TUNE_SEEDS:
                one('tune', arm, s, lr, steps_of[arm], None, False)
        best, tab = E._pick_lr(rows, code, task, arm, steps_of[arm])
        pick[arm] = best
        rec.write(kind='choice', task=task, arm=arm, lr=best, steps=steps_of[arm], table={str(k): v for k, v in tab.items()})
        print(f'choice {task} {arm} lr {best} steps {steps_of[arm]} table {tab}', flush=True)
    for s in E.FINAL_SEEDS:
        c = ch['plain_tmg']
        one('final', 'plain_tmg', s, c['lr'], c['steps'], None, True)  # determinism check vs main study
        for arm in ARMS_BC:
            one('final', arm, s, pick[arm], steps_of[arm], None, True)
    return 0


def _ci_cell(a, b, key='test_acc'):
    seeds = sorted(set(a) & set(b))
    d = [100 * (a[s][key] - b[s][key]) for s in seeds]
    ci = C.paired_ci(d)
    return ci, f'{ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] {ci["wins"]}/{ci["losses"]} (n={ci["n"]})'


def report():
    rows = _rows()
    # The run rows carry the identity of the file as it was when they ran (64b5595d8287ad4f); only this
    # report() function was edited afterwards (dict-merge bug), so use the identity recorded on the rows.
    ids = [r.get('code') for r in rows if r.get('kind') == 'final']
    code = max(set(ids), key=ids.count)
    print(f'current file identity {C.code_identity(*CODE_PATHS)}; run rows identity {code}; '
          f'distinct run identities {sorted(set(ids))}')
    ecode = C.code_identity(*E.CODE_PATHS)
    main_rows = [r for r in C.read_jsonl(E.NAME) if r.get('kind') == 'final' and r.get('code') == ecode]
    fin = [r for r in rows if r.get('kind') == 'final' and r.get('code') == code]
    print(f'explore code {code}; main code {ecode}; explore final rows {len(fin)}')
    for task in ('digits10', 'planted'):
        X, M = {}, {}
        for r in fin:
            if r['task'] == task:
                X.setdefault(r['arm'], {})[r['seed']] = r
        for r in main_rows:
            if r['task'] == task:
                M.setdefault(r['arm'], {})[r['seed']] = r
        if not X:
            continue
        print(f'\n## {task}\n')
        # determinism check
        same = [abs(X['plain_tmg'][s]['test_acc'] - M['plain_tmg'][s]['test_acc']) < 1e-9
                for s in E.FINAL_SEEDS if s in X.get('plain_tmg', {})]
        print(f'determinism: plain_tmg seeds 0-9 re-run identical test acc in {sum(same)}/{len(same)} seeds')
        # Part A
        print('\nPart A: E5a arms, fresh seeds 10-29 (and pooled with main seeds 0-9), test acc, points\n')
        print('| arm | mean test % (10-29) | vs plain_tmg 10-29 | verdict | vs plain_full 10-29 | vs randgate 10-29 | '
              'vs plain_tmg pooled 0-29 | verdict |')
        print('|---|---|---|---|---|---|---|---|')
        P = {a: {**M.get(a, {}), **{s: r for s, r in X.get(a, {}).items() if s in SEEDS_A}} for a in ARMS_A}
        A = {a: {s: r for s, r in X.get(a, {}).items() if s in SEEDS_A} for a in ARMS_A}
        for arm in ARMS_A:
            if arm == 'plain_tmg':
                print(f'| {arm} | {100 * np.mean([r["test_acc"] for r in A[arm].values()]):.2f} | - | - | - | - | - | - |')
                continue
            c1, s1 = _ci_cell(A[arm], A['plain_tmg'])
            _, s2 = _ci_cell(A[arm], A['plain_full']) if arm != 'plain_full' else (None, '-')
            s3 = _ci_cell(A[arm], A['randgate'])[1] if arm in ('gate', 'scale') else '-'
            c4, s4 = _ci_cell(P[arm], P['plain_tmg'])
            print(f'| {arm} | {100 * np.mean([r["test_acc"] for r in A[arm].values()]):.2f} | {s1} | '
                  f'{E.verdict_gain(c1)} | {s2} | {s3} | {s4} | {E.verdict_gain(c4)} |')
        # Parts B, C
        ch = {r['arm']: r for r in rows if r.get('kind') == 'choice' and r.get('code') == code and r['task'] == task}
        print('\nParts B and C (seeds 0-9), test acc, paired differences in points\n')
        print('| arm | LR | steps | test % | params | hidden widths (mean) | saving | vs plain_tmg | vs plain_full | '
              'vs freeze | vs freeze_td | vs small_fixed |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for arm in ARMS_BC:
            if arm not in X:
                continue
            rs = [X[arm][s] for s in sorted(X[arm])]
            sav = np.mean([r['saving'] for r in rs]) if 'saving' in rs[0] else (
                1 - ch[arm]['steps'] / ch['freeze0']['steps'] if arm == 'stop_equal' else float('nan'))
            cells = []
            for ref, src in (('plain_tmg', M), ('plain_full', M), ('freeze', M), ('freeze_td', M), ('small_fixed', X)):
                if ref == arm or ref not in src or (ref in ('freeze', 'freeze_td') and arm not in ('stop_equal', 'freeze0')) or \
                        (ref == 'small_fixed' and not arm.startswith('prune')):
                    cells.append('-')
                    continue
                ci, s = _ci_cell(X[arm], src[ref])
                cells.append(s + (f' {E.verdict_gain(ci)}' if ref not in ('freeze', 'freeze_td') else ''))
            W = np.mean([r['widths'] for r in rs], 0)
            print(f'| {arm} | {ch[arm]["lr"]} | {ch[arm]["steps"]} | {100 * np.mean([r["test_acc"] for r in rs]):.2f} | '
                  f'{np.mean([r["params"] for r in rs]):.0f} | {np.round(W, 1).tolist()} | {sav:.3f} | ' + ' | '.join(cells) + ' |')
        for arm in ('stop_equal', 'freeze0'):
            if arm in X:
                rs = list(X[arm].values())
                ci, _ = _ci_cell(X[arm], M['plain_tmg'])
                sav = np.mean([r['saving'] for r in rs]) if 'saving' in rs[0] else 1 - ch[arm]['steps'] / ch['freeze0']['steps']
                print(f'{arm}: E5c compute mark vs plain_tmg (saving {sav:.3f}): {E.verdict_compute(sav, ci)}')
                if 'frozen_at' in rs[0]:
                    fa = np.array([[(f if f is not None else -1) for f in r['frozen_at']] for r in rs])
                    print(f'   frozen_at median {np.median(fa, 0).astype(int).tolist()} min {fa.min(0).tolist()} '
                          f'max {fa.max(0).tolist()}')
        for a, b in (('prune_low', 'prune_high'), ('prune_low', 'prune_rand')):
            if a in X and b in X:
                ci, s = _ci_cell(X[a], X[b])
                print(f'{a} - {b}: {s} {E.verdict_gain(ci)}')
        for arm in ('prune_low', 'prune_high', 'prune_rand'):
            if arm in X:
                rs = list(X[arm].values())
                srcs = np.bincount([m['src'] for r in rs for m in r['moves'] if not m.get('skipped')], minlength=4)
                print(f'{arm}: removals per source layer {srcs.tolist()}; skipped moves '
                      f'{sum(1 for r in rs for m in r["moves"] if m.get("skipped"))}')
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc >= 2 and argv[1] == 'report':
        return report()
    if argc >= 3 and argv[1] == 'run':
        return run(argv[2])
    print(__doc__)
    return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
