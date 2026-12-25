"""E2 follow-up (EXTRA, not pre-registered; written after seeing the first E2 tables).

Why: in the main E2 run the EXTRA arm `hfeat` (base hidden activations appended to x) beat its
equal-param plain baseline. But base + hfeat together form a 2-hidden-layer net with a skip from x,
trained in two stages, so a 1-hidden-layer plain baseline is not a fair control. Arms here:

  hfeat_e2e    the SAME architecture trained jointly end-to-end:
               h1 = relu(A x + a), h2 = relu(B [x, h1] + b), out = c . h2 + c0
               (params = params(base) + params(hfeat) - (w + 1): no base output head).
  mlp2_pipeH   plain MLP(d, [v, v]) with params >= params(base) + params(hfeat).
  plain_pipeH  plain MLP(d, [v]) with params >= params(base) + params(hfeat).

Same protocol as e2_feedback.py: 4000 SGD(momentum 0.9) steps, batch 64, LR from {0.01, 0.03, 0.1} picked
on val with tuning seeds 100-102, final seeds 0-9 with test read once per (arm, seed). Pairs with the
main run's `hfeat` arm by seed (data, init seed and batch order are fixed by the seed).

Also `diag`: E2c dynamics on the tuning seeds (val only): trains rec3_last / rec3_avg at the LR the main
run selected and reports how the per-pass outputs s_1, s_2, s_3 relate.

Usage: e2_followup.py run TASK REGIME | e2_followup.py diag
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C
import e2_feedback as E

NAME = 'e2_followup'


class SkipNet(nn.Module):
    def __init__(self, d, w, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.A, self.B, self.c = nn.Linear(d, w), nn.Linear(d + w, w), nn.Linear(w, 1)
        with torch.no_grad():
            for L in (self.A, self.B, self.c):
                bound = (6.0 / L.in_features) ** 0.5
                L.weight.uniform_(-bound, bound, generator=g)
                L.bias.zero_()

    def forward(self, x):
        h1 = F.relu(self.A(x))
        h2 = F.relu(self.B(torch.cat([x, h1], 1)))
        return self.c(h2).squeeze(-1)


def mlp2_width_for(d, target):
    v = 1
    while E.mlp_params(d, [v, v]) < target:
        v += 1
    return v


def make(arm, d, w, seed):
    P = E.mlp_params(d, [w]) + E.mlp_params(d + w, [w])
    if arm == 'hfeat_e2e':
        return SkipNet(d, w, seed)
    if arm == 'mlp2_pipeH':
        v = mlp2_width_for(d, P)
        return C.MLP(d, [v, v], 1, seed=seed)
    if arm == 'plain_pipeH':
        return C.MLP(d, [E.plain_width_for(d, P)], 1, seed=seed)
    raise ValueError(arm)


def train_eval(arm, D, w, lr, seed, steps, with_test):
    t0 = time.time()
    m = make(arm, D['d_in'], w, seed)
    E.train(m, D['Xtr'], D['ytr'], lr, seed, steps)
    va = C.evaluate(m, D['Xva'], D['yva'], 1)
    out = dict(params=C.n_params(m), val_acc=va[0], val_loss=va[1], finite=E.finite(m))
    if with_test:
        te = C.evaluate(m, D['Xte'], D['yte'], 1)
        out.update(test_acc=te[0], test_loss=te[1])
    out['sec'] = round(time.time() - t0, 3)
    return out


def cmd_run(rec, task, regime):
    w = E.MID_W if regime == 'mid' else E.cap_width(task)
    run_id = f'{task}-{regime}-{time.strftime("%Y%m%dT%H%M%S")}'
    common = dict(run_id=run_id, task=task, regime=regime, width=w, steps=E.STEPS)
    arms = ('hfeat_e2e', 'mlp2_pipeH', 'plain_pipeH')
    data = {s: C.TASKS[task](s) for s in E.TUNE_SEEDS}
    sel = {}
    for arm in arms:
        rows = []
        for lr in E.LRS:
            accs, losses = [], []
            for s in E.TUNE_SEEDS:
                o = train_eval(arm, data[s], w, lr, s, E.STEPS, with_test=False)
                accs.append(o['val_acc'])
                losses.append(o['val_loss'])
                rec.write(phase='tune', **common, arm=arm, lr=lr, seed=s, **o)
            rows.append((lr, accs, losses))
        lr, accs, _ = E.pick_lr(rows)
        sel[arm] = lr
        rec.write(phase='select', **common, arm=arm, lr=lr, mean_val_acc=float(np.mean(accs)),
                  grid={str(r[0]): float(np.mean(r[1])) for r in rows})
    for s in E.FINAL_SEEDS:
        D = C.TASKS[task](s)
        for arm in arms:
            o = train_eval(arm, D, w, sel[arm], s, E.STEPS, with_test=True)
            rec.write(phase='final', **common, arm=arm, lr=sel[arm], seed=s, **o)
    rec.write(phase='done', **common, sel=sel)
    print(task, regime, 'done', sel, flush=True)
    return 0


def cmd_diag(rec):
    rows = C.read_jsonl(E.NAME)
    done = {(r['task'], r['regime']): r for r in rows if r.get('phase') == 'done'}
    for (task, regime), d in sorted(done.items()):
        w = d['width']
        for arm in ('rec3_last', 'rec3_avg'):
            lr = d['sel'][arm]
            for s in E.TUNE_SEEDS:
                D = C.TASKS[task](s)
                m = E.RecNet(D['d_in'], w, 1, 3, True, 'last' if arm.endswith('last') else 'avg', s)
                E.train(m, D['Xtr'], D['ytr'], lr, s, E.STEPS)
                with torch.no_grad():
                    S = [o.numpy() for o in m.outputs(D['Xva'])]
                y = D['yva'].numpy()
                acc = [float(((o > 0) == y).mean()) for o in S]
                flips_13 = float(((S[0] > 0) != (S[2] > 0)).mean())
                flips_12 = float(((S[0] > 0) != (S[1] > 0)).mean())
                rec.write(phase='diag', task=task, regime=regime, width=w, arm=arm, lr=lr, seed=s,
                          val_acc_per_pass=acc, mean_abs_s=[float(np.abs(o).mean()) for o in S],
                          corr_s1_s2=float(np.corrcoef(S[0], S[1])[0, 1]),
                          corr_s1_s3=float(np.corrcoef(S[0], S[2])[0, 1]),
                          sign_change_1to2=flips_12, sign_change_1to3=flips_13,
                          U_norm=float(m.U[0].detach().norm()), finite=E.finite(m))
                print(task, regime, arm, s, [round(a, 3) for a in acc], round(flips_12, 3), round(flips_13, 3),
                      [round(float(np.abs(o).mean()), 2) for o in S], flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder(NAME, [__file__, E.__file__, C.__file__])
    if argc >= 2 and argv[1] == 'run':
        return cmd_run(rec, argv[2], argv[3])
    if argc >= 2 and argv[1] == 'diag':
        return cmd_diag(rec)
    print(__doc__)
    return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
