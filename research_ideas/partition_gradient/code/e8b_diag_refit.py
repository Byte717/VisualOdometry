"""E8b, exploratory diagnostic (added after the main runs): where does the refit (before V is quantised) have a
larger K-FAC error than the original V with the same quantised U?

The main runs counted 4 such (layer, r, b) cells in every planted and global net and none on digits10
(results/e8b_*.jsonl, kind 'check_refit_mono'). Hypothesis: they are the 1 x 64 output layer at r = 1, where u is
a single number, so quantising it is exact and the original factors reproduce Delta W up to rounding; the
SPEC's ridge eps = 1e-8 tr(U_q^T G U_q) / r then shrinks V by about 1e-8 relative, which is larger than rounding.
This script lists every violating cell on the tuning nets (seeds 100-102; val data is not even read) with its
size relative to E0 = |B Delta W A|_F^2, and the same cell refit without the ridge (torch.linalg.lstsq).

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e8b_diag_refit.py
Output: results/e8b_diag_refit.jsonl
"""
import torch

import common as C
import e7b_lib as E
import e8b_lib as Q
from e7b_posthoc import Net

TASKS = ['digits10', 'planted', 'global']
TUNE = [100, 101, 102]


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e8b_diag_refit', [__file__, C.__file__, E.__file__, Q.__file__,
                                        __file__.replace('e8b_diag_refit.py', 'e7b_posthoc.py'),
                                        __file__.replace('e8b_diag_refit.py', 'e6c_kfac.py')])
    print('code', rec.code, flush=True)
    for task in TASKS:
        for s in TUNE:
            net = Net(task, s)
            svd = net.svd('dW', 'kfac')
            nviol = 0
            for l, (m, n) in enumerate(net.shapes):
                (A, Ai), (B, Bi) = net.metric[l]
                dW = net.dW[l]
                G = B.T @ B
                e0 = Q.werr(B, A, dW)
                P, S, Qh, Bi_, Ai_ = svd[l]
                for r in range(1, len(S) + 1):
                    U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi_, Ai=Ai_)
                    for b in Q.BITS:
                        Uq = Q.quantise_cols_b(U, b)
                        Vr = Q.refit_V(Uq, G, dW)
                        pp = Q.werr(B, A, dW - Uq @ V)
                        pr = Q.werr(B, A, dW - Uq @ Vr)
                        if pr > pp * (1 + 1e-9) + 1e-300:
                            nviol += 1
                            Vl = torch.linalg.lstsq(B @ Uq, B @ dW).solution
                            pl = Q.werr(B, A, dW - Uq @ Vl)
                            row = dict(kind='violation', task=task, seed=s, layer=l, shape=[m, n], r=r, b=b,
                                       u_quant_exact=bool(torch.equal(Uq, U)), E0=e0, pre_plain=pp, pre_refit=pr,
                                       pre_lstsq=pl, plain_rel_E0=pp / e0, refit_rel_E0=pr / e0, lstsq_rel_E0=pl / e0,
                                       V_rel_change=float((Vr - V).abs().max() / V.abs().max()),
                                       final_err_plain=Q.werr(B, A, dW - Uq @ Q.quantise_rows_b(V, b)),
                                       final_err_refit=Q.werr(B, A, dW - Uq @ Q.quantise_rows_b(Vr, b)))
                            rec.write(**row)
                            print(task, s, 'layer', l, (m, n), 'r', r, 'b', b, 'u exact', row['u_quant_exact'],
                                  f'plain/E0 {pp / e0:.2e} refit/E0 {pr / e0:.2e} lstsq/E0 {pl / e0:.2e} '
                                  f'V change {row["V_rel_change"]:.1e} final plain/E0 '
                                  f'{row["final_err_plain"] / e0:.3e} final refit/E0 {row["final_err_refit"] / e0:.3e}',
                                  flush=True)
            rec.write(kind='net', task=task, seed=s, violations=nviol)
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
