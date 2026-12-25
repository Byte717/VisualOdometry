"""Reviewer T5 round 1: checks that indep.py (my unstacked reimplementation) is faithful to SPEC_T5 and agrees with
the builder's stacked code on the same inputs (float tolerance; bit equality is not expected).
- my init == t3_extrap.make_loop init (exact), all variants, seeds 0, 9;
- my training stream (3 steps) == t3_extrap.batch_fn (exact), and my e stream == t5_run.batch_fn's (exact);
- on T4c's trained final nets (seeds 0, 1): my multiT loss and gradient vs t5_run.MultiStack + multi_loss
  (weights 1/5), my randT loss vs t3_stack.StackMLP with per-example pass counts; max abs difference.
Prints results; writes indep_check.jsonl."""
import os

import numpy as np
import torch
import torch.nn.functional as F

import vrec as V
import indep as I
import t3_extrap as E
import t5_run as R
import t3_stack as S
import t4cd_extrap as X4


def main(argc: int, *argv: str) -> int:
    I.C.setup(1)
    rec = V.VRec('indep_check', I.CODE + R.CODE)
    make = I.task()
    data = X4.Data()
    ok = True
    for v in ('add', 'lin', 'mlp'):
        for s in (0, 9):
            a = I.build(v, s).state_dict()
            b = E.make_loop(v, 2, 3, 3, s, 50).state_dict()
            eq = all(torch.equal(a[k], b[k]) for k in a) and set(a) == set(b)
            ok &= eq
            rec.write(check='init', variant=v, seed=s, equal=bool(eq))
    seeds = [0, 3]
    bf = R.batch_fn(seeds, data, 'randT', False)
    gens = {s: torch.Generator().manual_seed(70_000 + s) for s in seeds}
    egens = {s: torch.Generator().manual_seed(71_000 + s) for s in seeds}
    for step in range(1, 4):
        Xb, yb, Tb = bf(step)
        for g, s in enumerate(seeds):
            Ks = torch.randint(1, 4, (128,), generator=gens[s])
            X, y = make(128, gens[s], Ks)
            e = torch.randint(0, 5, (128,), generator=egens[s])
            eq = torch.equal(X, Xb[g]) and torch.equal(y, yb[g]) and torch.equal(Ks + e, Tb[g])
            ok &= eq
            rec.write(check='stream', step=step, seed=s, equal=bool(eq))
    print('init and stream checks:', 'ok' if ok else 'FAILED')
    for v in ('add', 'lin', 'mlp'):
        mods = []
        for s in (0, 1):
            m = E.make_loop(v, 2, 3, 3, s, 50)
            m.load_state_dict(torch.load(os.path.join(X4.NETS, f't4c_final_{v}_23_s{s}.pt'), weights_only=True))
            mods.append(m)
        bfm = R.batch_fn([0, 1], data, 'randT', False)
        Xb, yb, Tb = bfm(1)
        Ks = Tb.clone()
        bf0 = E.batch_fn([0, 1], [0, 0], data)
        _, _, Kb = bf0(1)
        # multiT
        St = R.MultiStack(mods)
        outs = St.forward_multi(Xb, Kb, 5)
        lm = R.multi_loss(outs, yb, (0.2,) * 5, 6, St.G)
        St.zero_grad()
        lm.sum().backward()
        gst = [p.grad.clone() for p in St.params()]
        worst_l, worst_g = 0.0, 0.0
        for g, m in enumerate(mods):
            m.zero_grad()
            l = I.loss_multiT(m, Xb[g], yb[g], Kb[g])
            l.backward()
            worst_l = max(worst_l, abs(float(l.detach()) - float(lm[g].detach())))
            # stacked parameter order: W[0..5], b[0..5], path
            base = [m.base.layers[k].weight.grad for k in range(6)] + [m.base.layers[k].bias.grad for k in range(6)]
            path = ([m.alpha.grad] if v == 'add' else [m.Fp.weight.grad] if v == 'lin' else
                    [m.G1.weight.grad, m.G1.bias.grad, m.G2.weight.grad, m.G2.bias.grad])
            for a_, b_ in zip(base + path, gst):
                worst_g = max(worst_g, float((a_ - b_[g]).abs().max()))
        rec.write(check='multiT loss/grad vs builder', variant=v, max_loss_diff=worst_l, max_grad_diff=worst_g,
                  losses=[float(x) for x in lm.detach()])
        print(f'{v} multiT: |loss diff| {worst_l:.3g}, |grad diff| {worst_g:.3g}, builder losses {[round(float(x), 5) for x in lm.detach()]}')
        # randT
        St2 = S.StackMLP(mods)
        out = St2.forward(Xb, Tb)
        lr_ = F.cross_entropy(out.reshape(-1, 6), yb.reshape(-1), reduction='none').view(2, -1).mean(1)
        worst = 0.0
        with torch.no_grad():
            for g, m in enumerate(mods):
                worst = max(worst, abs(float(I.loss_randT(m, Xb[g], yb[g], Tb[g])) - float(lr_[g])))
        rec.write(check='randT loss vs builder', variant=v, max_loss_diff=worst, losses=[float(x) for x in lr_])
        print(f'{v} randT: |loss diff| {worst:.3g}, builder losses {[round(float(x), 5) for x in lr_]}')
    return 0 if ok else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
