"""T4b exploratory (not pre-registered; decided after seeing the T4b table): test accuracy of every probed looped
net at every T in 1..8, from the weights saved by t4ab_cut.py (seeds 0-9) and t4ab_fresh.py (T2, seeds 10-19).
Fills in the pass counts the SPEC's probe set skips (for example T = 5 for a T_train = 3 net), to see whether
accuracy depends on the parity of T. The loaded net's test accuracy at T_train must equal the probe row exactly.

Usage (from code/): t4ab_curve.py      Writes results/t4ab_curve.jsonl (one row per net).
"""
import os

import torch

import tcommon as T
from tcommon import C
import t1_lib as L
import t2_lib as L2
import t4ab_cut as X

SCRIPT = 't4ab_curve.py'
NAME = 't4ab_curve'
TS = list(range(1, 9))


@torch.no_grad()
def main(argc: int, *argv: str) -> int:
    C.setup(1)
    here = os.path.dirname(os.path.abspath(__file__))
    rec = T.Recorder(NAME, X.code_paths() + [os.path.join(here, SCRIPT)])
    have = {(r['source'], r['arm'], r['task'], r['seed']) for r in L.read_rows(NAME)}
    rows = [(r, 'cut') for r in L.read_rows('t4ab_cut') if r.get('match')]
    rows += [(r, 'fresh') for r in L.read_rows('t4ab_fresh') if r.get('match') is not False and 'error' not in r]
    n_ok = 0
    for r, kind in rows:
        src = r['source'] if kind == 'cut' else 'T2fresh'
        if (src, r['arm'], r['task'], r['seed']) in have:
            continue
        s, task = r['seed'], r['task']
        cfg = dict(variant=r['variant'], i=r['i'], j=r['j'], T=r['T_train'])
        D = L.data(task, s)
        if src == 'T1':
            t1row = next(x for x in L.read_rows('t1_final') if x['arch'] == 'mlp64' and x['task'] == task
                         and x['arm'] == r['arm'] and x['seed'] == s)
            base = L.load_base('mlp64', task, s, t1row['base_lr'], t1row['base_steps'])
            m = L.build(r['arm'], base, cfg, s)[0]
        else:
            m = L2.make_loop(D, 64, (cfg['variant'], cfg['i'], cfg['j'], cfg['T']), s)
        m.load_state_dict(torch.load(os.path.join(X.NETS, f'{src}_{r["arm"]}_{task}_s{s}.pt'), weights_only=True))
        acc = {str(t): L.evaluate(lambda Xx, t=t: m(Xx, T=t), D['Xte'], D['yte'], D['n_out'])[0] for t in TS}
        ok = acc[str(cfg['T'])] == r['test_by_T'][str(cfg['T'])]
        n_ok += int(ok)
        rec.write(source=src, arm=r['arm'], task=task, seed=s, variant=cfg['variant'], i=cfg['i'], j=cfg['j'],
                  T_train=cfg['T'], diverged=r['diverged'], test_by_T=acc, check_T_train=bool(ok))
    print(f'EXIT curve 0 ({n_ok} checks equal)', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
