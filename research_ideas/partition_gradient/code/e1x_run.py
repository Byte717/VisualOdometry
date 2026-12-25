"""E1x (EXPLORATORY, not pre-registered): is the E1 verdict an artifact of the LR grid's lower edge?

In the pre-registered tuning most arms on planted/global picked lr = 0.01, the smallest grid value.
This script extends the grid downwards with {0.001, 0.003} on the SAME tuning seeds 100-102 (val only),
re-selects every arm's LR and every H1.x pick on the combined 6-value grid with the same rules, and
re-runs the final seeds 0-9 into separate result files. The pre-registered E1 results are untouched.

Usage (from code/):
  python e1x_run.py tune <task> <regime>    # LRs 0.001, 0.003 only -> results/e1x_tune.jsonl
  python e1x_run.py select                  # e1_tune + e1x_tune -> results/e1x_select.jsonl
  python e1x_run.py final <task> <regime>   # -> results/e1x_final.jsonl, e1x_parts.jsonl
"""
import numpy as np

import common as C
import e1_lib as L
import e1_run as E

NEW_LRS = (0.001, 0.003)
ALL_LRS = NEW_LRS + tuple(L.LRS)


def code_paths():
    return [__file__] + E.code_paths()


def mode_tune(task, regime):
    rec = C.Recorder('e1x_tune', code_paths())
    rp = C.Recorder('e1x_parts', code_paths())
    arms = {a: list(NEW_LRS) for a in E.all_arms(True)}
    arms[('dp',)] = list(NEW_LRS)
    arms[('serial',)] = list(NEW_LRS)
    for s in E.TUNE_SEEDS:
        rt, ni = E.run_seed(task, regime, s, 'tune', arms, rec, rp)
        print(f'tune-x {task} {regime} seed {s}: {rt:.1f}s, {ni} instances', flush=True)
    return 0


def mode_select():
    rows = C.read_jsonl('e1_tune') + C.read_jsonl('e1x_tune')
    rec = C.Recorder('e1x_select', code_paths())
    for task in E.TASKS:
        for regime in E.REGIMES:
            last = {}
            for r in rows:
                if r['task'] == task and r['regime'] == regime:
                    last[(r['arm'], r['lr'], r['seed'])] = r
            if not last:
                continue
            choice = {}
            for an in sorted({k[0] for k in last}):
                best = None
                for lr in ALL_LRS:
                    vals = [last[(an, lr, s)] for s in E.TUNE_SEEDS if (an, lr, s) in last]
                    if len(vals) < len(E.TUNE_SEEDS):
                        continue
                    va = float(np.mean([v['val_acc'] for v in vals]))
                    vl = float(np.mean([v['val_loss'] for v in vals]))
                    if best is None or (va, -vl) > (best[1], -best[2]):
                        best = (lr, va, vl)
                if best is not None:
                    choice[an] = best
                    rec.write(kind='lr', task=task, regime=regime, arm=an, lr=best[0], tune_val_acc=best[1],
                              tune_val_loss=best[2])

            def merge_of(an):
                return an.split('|')[1] if '|' in an else an

            choice = {an: v for an, v in choice.items() if '|' not in an or an.split('|')[0] in L.PARTS}
            one = [an for an in choice if merge_of(an) in E.ONE_MODEL_MERGES + ('disjoint',)]
            h11 = max(one, key=lambda an: (choice[an][1], -choice[an][2]))
            probe = [an for an in one if not an.startswith('random|') and merge_of(an) in E.ONE_MODEL_MERGES]
            h12 = max(probe, key=lambda an: (choice[an][1], -choice[an][2]))
            picks = {'H1.1': h11, 'H1.2': h12, 'H1.2_ref': 'random|' + '|'.join(h12.split('|')[1:])}
            for m in ('route', 'softmix'):
                cand = [an for an in choice if merge_of(an) == m]
                picks['H1.3_' + m] = max(cand, key=lambda an: (choice[an][1], -choice[an][2]))
            rec.write(kind='picks', task=task, regime=regime, picks=picks,
                      tune_val={k: choice[v][1] for k, v in picks.items()},
                      dp_tune_val=choice['dp'][1], serial_tune_val=choice['serial'][1])
            print(task, regime, picks, flush=True)
    return 0


def mode_final(task, regime):
    sel = [r for r in C.read_jsonl('e1x_select') if r['task'] == task and r['regime'] == regime and r['kind'] == 'lr']
    lrs = {E.parse_arm(r['arm']): [r['lr']] for r in sel}
    rec = C.Recorder('e1x_final', code_paths())
    rp = C.Recorder('e1x_parts', code_paths())
    for s in E.FINAL_SEEDS:
        rt, ni = E.run_seed(task, regime, s, 'final', lrs, rec, rp)
        print(f'final-x {task} {regime} seed {s}: {rt:.1f}s, {ni} instances', flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 2:
        print(__doc__)
        return 2
    if argv[1] == 'select':
        return mode_select()
    if argv[1] == 'tune':
        return mode_tune(argv[2], argv[3])
    if argv[1] == 'final':
        return mode_final(argv[2], argv[3])
    print('unknown mode')
    return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
