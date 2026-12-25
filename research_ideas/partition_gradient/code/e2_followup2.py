"""E2 follow-up 2 (EXTRA, not pre-registered; written after the E2c dynamics diagnostic).

Observation that motivated it: in every rec3 run the pass-3 decision equalled the pass-1 decision.
Reason (algebra): if the ReLU pattern does not change across passes, the tied scalar recurrence is affine in
the fed-back logit, s_t = c + g s_{t-1} with c = s_1 and g = sum over active units of w2_i U_i, so
s_t = c (1 + g + ... + g^(t-1)). For odd t that factor is > 0 for every real g, so the odd-pass decision
equals the pass-1 decision. Two ways around it, tested here:
  rec2_last, rec4_last  scalar logit feedback with an EVEN number of passes (factor can be negative).
  rech3_last/rech3_avg  HIDDEN-STATE feedback: h_t = relu(W1 x + V h_{t-1} + b1), h_0 = 0,
                        s_t = w2 . h_t + b2; 3 passes, tied weights (V is w x w).
Controls: plain_eqV = plain MLP(d,[v]) with params >= params(rech3); mlp3V = MLP(d,[v]*3) with
params >= params(rech3). Protocol as e2_feedback.py (4000 steps, batch 64, SGD momentum 0.9, LR picked on
val with tuning seeds 100-102, final seeds 0-9, test read once per (arm, seed)).

Usage: e2_followup2.py run TASK REGIME
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C
import e2_feedback as E

NAME = 'e2_followup2'


class HRecNet(nn.Module):
    def __init__(self, d, w, passes, loss_mode, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.passes, self.loss_mode = passes, loss_mode
        self.W1, self.V, self.W2 = nn.Linear(d, w), nn.Linear(w, w, bias=False), nn.Linear(w, 1)
        with torch.no_grad():
            b1 = math.sqrt(6.0 / (d + w))
            self.W1.weight.uniform_(-b1, b1, generator=g)
            self.V.weight.uniform_(-b1, b1, generator=g)
            self.W2.weight.uniform_(-math.sqrt(6.0 / w), math.sqrt(6.0 / w), generator=g)
            self.W1.bias.zero_()
            self.W2.bias.zero_()

    def outputs(self, x):
        a = self.W1(x)
        h, outs = None, []
        for t in range(self.passes):
            h = F.relu(a if t == 0 else a + self.V(h))
            outs.append(self.W2(h).squeeze(-1))
        return outs

    def forward(self, x):
        return self.outputs(x)[-1]

    def train_loss(self, x, y):
        outs = self.outputs(x)
        if self.loss_mode == 'last':
            return C.loss_fn(outs[-1], y, 1)
        return sum(C.loss_fn(o, y, 1) for o in outs) / len(outs)


def rech_params(d, w):
    return E.mlp_params(d, [w]) + w * w


def make(arm, d, w, seed):
    if arm == 'rec2_last':
        return E.RecNet(d, w, 1, 2, True, 'last', seed)
    if arm == 'rec4_last':
        return E.RecNet(d, w, 1, 4, True, 'last', seed)
    if arm in ('rech3_last', 'rech3_avg'):
        return HRecNet(d, w, 3, arm.split('_')[1], seed)
    if arm == 'plain_eqV':
        return C.MLP(d, [E.plain_width_for(d, rech_params(d, w))], 1, seed=seed)
    if arm == 'mlp3V':
        return C.MLP(d, [E.mlp3_width_for(d, rech_params(d, w))] * 3, 1, seed=seed)
    raise ValueError(arm)


def train_eval(arm, D, w, lr, seed, with_test):
    t0 = time.time()
    m = make(arm, D['d_in'], w, seed)
    E.train(m, D['Xtr'], D['ytr'], lr, seed, E.STEPS)
    va = C.evaluate(m, D['Xva'], D['yva'], 1)
    out = dict(params=C.n_params(m), val_acc=va[0], val_loss=va[1], finite=E.finite(m))
    if with_test:
        te = C.evaluate(m, D['Xte'], D['yte'], 1)
        out.update(test_acc=te[0], test_loss=te[1])
    if hasattr(m, 'outputs'):
        with torch.no_grad():
            S = [o.numpy() for o in m.outputs(D['Xva'])]
        y = D['yva'].numpy()
        out['val_acc_per_pass'] = [float(((o > 0) == y).mean()) for o in S]
        out['val_sign_change_first_to_last'] = float(((S[0] > 0) != (S[-1] > 0)).mean())
    out['sec'] = round(time.time() - t0, 3)
    return out


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 4 or argv[1] != 'run':
        print(__doc__)
        return 2
    task, regime = argv[2], argv[3]
    rec = C.Recorder(NAME, [__file__, E.__file__, C.__file__])
    w = E.MID_W if regime == 'mid' else E.cap_width(task)
    run_id = f'{task}-{regime}-{time.strftime("%Y%m%dT%H%M%S")}'
    common = dict(run_id=run_id, task=task, regime=regime, width=w, steps=E.STEPS)
    arms = ('rec2_last', 'rec4_last', 'rech3_last', 'rech3_avg', 'plain_eqV', 'mlp3V')
    data = {s: C.TASKS[task](s) for s in E.TUNE_SEEDS}
    sel, best = {}, {}
    for arm in arms:
        rows = []
        for lr in E.LRS:
            accs, losses = [], []
            for s in E.TUNE_SEEDS:
                o = train_eval(arm, data[s], w, lr, s, with_test=False)
                accs.append(o['val_acc'])
                losses.append(o['val_loss'])
                rec.write(phase='tune', **common, arm=arm, lr=lr, seed=s, **o)
            rows.append((lr, accs, losses))
        lr, accs, losses = E.pick_lr(rows)
        sel[arm], best[arm] = lr, (float(np.mean(accs)), float(np.mean(losses)))
        rec.write(phase='select', **common, arm=arm, lr=lr, mean_val_acc=float(np.mean(accs)),
                  grid={str(r[0]): float(np.mean(r[1])) for r in rows})
    pick = min(('rech3_last', 'rech3_avg'), key=lambda a: (-best[a][0], best[a][1]))
    rec.write(phase='select_variant', **common, family='rech3', picked=pick,
              mean_val_acc={a: best[a][0] for a in ('rech3_last', 'rech3_avg')})
    for s in E.FINAL_SEEDS:
        D = C.TASKS[task](s)
        for arm in arms:
            o = train_eval(arm, D, w, sel[arm], s, with_test=True)
            rec.write(phase='final', **common, arm=arm, lr=sel[arm], seed=s, **o)
    rec.write(phase='done', **common, sel=sel, variant={'rech3': pick})
    print(task, regime, 'done', sel, pick, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
