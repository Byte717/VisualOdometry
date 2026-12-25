"""E2c mechanism check (diagnostic only; tuning seeds, val split; no test, no selection).

Claim being checked: for the tied scalar-feedback net, if an input's set of active ReLU units is the same
in passes 1..3, then s_t = c (1 + g + ... + g^(t-1)) with c = s_1, g = sum over active units of w2_i U_i,
so sign(s_3) = sign(s_1). This script measures, per val input:
  - whether the active set changes between passes (pass 1 vs 2, pass 1 vs 3),
  - the local gain g(x) on the pass-1 pattern, and how well c (1 + g + g^2) reproduces s_3 when the
    pattern is unchanged (max abs error),
  - the share of decisions changed pass 1 -> 3,
  - the products w2_i U_i: if they all share one sign, phi_x(z) = w2 . relu(a + U z) + b2 is monotone in z
    for every x, and then sign(s_3) = sign(s_1) holds even when the ReLU pattern changes.
Uses rec3_last and rec3_avg at the LR the main E2 run selected, tuning seed 100.

Usage: e2_diag2.py
"""
import numpy as np
import torch
import torch.nn.functional as F

import common as C
import e2_feedback as E


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e2_diag2', [__file__, E.__file__, C.__file__])
    rows = C.read_jsonl(E.NAME)
    done = {(r['task'], r['regime']): r for r in rows if r.get('phase') == 'done'}
    for (task, regime), d in sorted(done.items()):
        for arm in ('rec3_last', 'rec3_avg'):
            s = 100
            D = C.TASKS[task](s)
            m = E.RecNet(D['d_in'], d['width'], 1, 3, True, arm.split('_')[1], s)
            E.train(m, D['Xtr'], D['ytr'], d['sel'][arm], s, E.STEPS)
            with torch.no_grad():
                x = D['Xva']
                a = m.W1[0](x)
                U = m.U[0][:, 0]
                w2, b2 = m.W2[0].weight[0], m.W2[0].bias[0]
                pats, ss, sprev = [], [], torch.zeros(len(x))
                for t in range(3):
                    pre = a + sprev[:, None] * U[None, :]
                    pats.append(pre > 0)
                    sprev = F.relu(pre) @ w2 + b2
                    ss.append(sprev)
                same12 = (pats[0] == pats[1]).all(1)
                same123 = same12 & (pats[0] == pats[2]).all(1)
                g = (pats[0].float() * (w2 * U)[None, :]).sum(1)
                pred3 = ss[0] * (1 + g + g * g)
                err = (pred3 - ss[2]).abs()[same123]
                flip13 = ((ss[0] > 0) != (ss[2] > 0)).float().mean()
                flip13_changed = ((ss[0] > 0) != (ss[2] > 0))[~same123].float().mean() if (~same123).any() else torch.tensor(float('nan'))
            out = dict(task=task, regime=regime, width=d['width'], arm=arm, lr=d['sel'][arm], seed=s,
                       share_pattern_same_12=float(same12.float().mean()),
                       share_pattern_same_123=float(same123.float().mean()),
                       max_abs_err_affine_formula=float(err.max()) if len(err) else None,
                       share_g_below_minus1=float((g < -1).float().mean()),
                       share_decision_changed_13=float(flip13),
                       share_decision_changed_13_among_pattern_changed=float(flip13_changed),
                       w2U_products=[float(v) for v in (w2 * U)],
                       phi_monotone_sufficient=bool(((w2 * U) >= 0).all() or ((w2 * U) <= 0).all()),
                       finite=E.finite(m))
            rec.write(phase='diag2', **out)
            print(out, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
