"""Diagnostics from results/e5_training.jsonl (final seeds 0-9, val split only; no training, no test use)."""
import numpy as np

import common as C
import e5_training as E


def main(argc: int, *argv: str) -> int:
    code = C.code_identity(*E.CODE_PATHS)
    rows = [r for r in C.read_jsonl(E.NAME) if r.get('kind') == 'final' and r.get('code') == code]
    for task in ('digits10', 'planted'):
        R = {}
        for r in rows:
            if r['task'] == task:
                R.setdefault(r['arm'], []).append(r)
        print(f'\n## {task}')
        for arm in ('plain_tmg', 'plain_full', 'gate', 'realloc'):  # freeze stops early: no curve
            cur = np.array([[r['val_curve'][str(t)] for t in range(500, 3001, 500)] for r in R[arm]])
            print(f'val acc curve every 500 steps, {arm}: {np.round(100 * cur.mean(0), 2).tolist()}')
        for arm in ('gate', 'scale'):
            by6 = np.array([r['cos_mean_by_sixth'] for r in R[arm]])  # seeds x sixths x layers
            print(f'{arm}: mean cos(g_tr64, g_guide) per layer, by sixth of training (rows = sixths):')
            for i, row in enumerate(by6.mean(0)):
                print(f'   sixth {i + 1}: {np.round(row, 3).tolist()}')
        uh = [r['usefulness_hist'] for r in R['freeze']]
        w1 = np.array([u[0] for u in uh])
        w2 = np.array([u[1] for u in uh])
        print(f'freeze: window-1 usefulness per layer (mean) {np.round(w1.mean(0), 4).tolist()}')
        print(f'freeze: window-2 usefulness per layer (mean) {np.round(w2.mean(0), 4).tolist()}; '
              f'ratio w2/w1 {np.round((w2 / w1).mean(0), 3).tolist()}')
        uh = np.array([r['usefulness_hist'] for r in R['realloc']])  # seeds x moves x 4
        print('realloc: usefulness per hidden layer at each move (mean over seeds):')
        for i, row in enumerate(uh.mean(0)):
            print(f'   move {i + 1} (step {300 * (i + 1)}): {np.round(row, 5).tolist()}')
        sizes = [r['params0'] for r in R['plain_tmg']][:1]
        print('param count at start', sizes)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
