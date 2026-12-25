"""T5 post-hoc diagnostics (decided AFTER seeing the T5 results; not pre-registered; they cannot change HT17).

Usage (from code/):  t5_posthoc.py curves | long
  curves  For every saved T5 net (protocols multiT, randT, scalarK-multiT, scalarK-randT): test accuracy at
          T = 1..12 passes on each test set K = 1..8, and the share of inputs whose prediction at T equals the
          prediction at T = 12. Question: is the answer already there after one pass (loop not needed)?
          Built-in check: acc(K, T) for T = K-1..K+4 equals the recorded eval rows exactly.
          Rows: results/t5_posthoc_curves.jsonl (one per (net, K)).
  long    lin and mlp, schemes multiT and randT, at their T4c-picked optimiser and lr but 20,000 steps instead of
          5,000 (seeds 0-9, 10-net stacks), with a checkpoint at 5,000 steps. Question: is the loss of P only
          under-training of the harder loss? Built-in check: the 5,000-step checkpoint rows must equal the main
          T5 rows bit for bit (constant lr, same stream; t3_stack's note). Nets are not saved.
          Rows: results/t5_posthoc_long.jsonl (protocols long20k-multiT, long20k-randT), same format as t5_run.
Both reuse t5_run.py by import; the 5,000-step checkpoint is added by wrapping the training functions.
"""
import os

import numpy as np
import torch

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_extrap as E
import t4cd_lib as LB
import t5_run as R

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = R.CODE + [os.path.abspath(__file__)]
TMAX = 12
LONG = 20_000
CKPT = 5_000
log = E.log


@torch.no_grad()
def curves():
    rec = T.Recorder('t5_posthoc_curves', CODE)
    rec.name = 't5_posthoc_curves'
    data = R.X4.Data()
    done = {(r['protocol'], r['cfg'], r['seed']) for r in LB.read(rec.name) if 'error' not in r}
    runs = [r for name in ('t5_multiT', 't5_randT') for r in LB.read(name) if r.get('kind') == 'run'
            and 'error' not in r]
    evals = {}
    for name in ('t5_multiT', 't5_randT'):
        for r in LB.read(name):
            if r.get('kind') == 'eval':
                evals[(r['protocol'], r['cfg'], r['seed'], r['K'], r['T'])] = r['test_acc']
    n_ok = n = 0
    for r in runs:
        if (r['protocol'], r['cfg'], r['seed']) in done:
            continue
        scalar = r['input'] == 'onehot+scalarK'
        m = E.make_loop(r['variant'], r['i'], r['j'], 3, r['seed'], r['d_in'])
        m.load_state_dict(torch.load(os.path.join(R.NETS, r['net_file']), weights_only=True))
        m.eval()
        ok = True
        for K in R.TEST_KS:
            Xt, yt = data(r['seed'])['test'][K]
            Xi = R.xform(Xt, K, scalar)
            maj = S.majority_rate(yt)
            acc, preds = [], []
            for TT in range(1, TMAX + 1):
                acc.append(S.score(E.AtT(m, TT), Xi, yt, E.N, maj)[0])
                preds.append(m(Xi, T=TT).argmax(-1))
            same12 = [float((p == preds[-1]).float().mean()) for p in preds]
            for TT in range(max(1, K - 1), K + R.E_MAX + 1):
                ok &= acc[TT - 1] == evals[(r['protocol'], r['cfg'], r['seed'], K, TT)]
            rec.write(item='t5-posthoc-curves', protocol=r['protocol'], cfg=r['cfg'], variant=r['variant'],
                      input=r['input'], seed=r['seed'], net_file=r['net_file'], K=K, acc_T=acc,
                      same_as_T12=same12, Tmax=TMAX)
        rec.write(item='t5-posthoc-curves', kind='reload', protocol=r['protocol'], cfg=r['cfg'], seed=r['seed'],
                  reload_check=bool(ok))
        n += 1
        n_ok += ok
        log(f"curves {r['protocol']} {r['cfg']} s{r['seed']}: reload check {'ok' if ok else 'FAILED'}")
    log(f'curves done; reload checks ok {n_ok} of {n}')


def long():
    rec = R.Rec('t5_posthoc_long')
    data = R.X4.Data()
    R.STEPS_OVERRIDE = LONG
    orig_ts, orig_tm = R.S.train_stack, R.train_stack_multi

    def ts(mods, kinds, lrs, bf, steps, ckpts, *a, **kw):
        return orig_ts(mods, kinds, lrs, bf, steps, set(ckpts) | {CKPT}, *a, **kw)

    def tm(mods, kinds, lrs, bf, steps, ckpts, *a, **kw):
        return orig_tm(mods, kinds, lrs, bf, steps, set(ckpts) | {CKPT}, *a, **kw)
    R.S.train_stack, R.train_stack_multi = ts, tm
    try:
        for scheme in ('multiT', 'randT'):
            for v in ('lin', 'mlp'):
                R.run_variant(rec, data, f'long20k-{scheme}', scheme, v, False,
                              weights=(1.0 / R.N_READ,) * R.N_READ if scheme == 'multiT' else None, save=False)
    finally:
        R.S.train_stack, R.train_stack_multi = orig_ts, orig_tm


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 2 or argv[1] not in ('curves', 'long'):
        raise SystemExit('mode: curves | long')
    if argv[1] == 'curves':
        curves()
    else:
        long()
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
