"""How far does the common size of the scene head wander from step to step at the learning rate training ends with (2e-5, batch 8)?
Head only, trunk frozen, cached training draws (aug.npz); the lean is read on clean training photos after every step."""
import copy

import numpy as np
import torch

import common as C
from heads import S, draw, loss_of, table


def main(argc, *argv):
    torch.set_num_threads(6)
    for m in S:
        head = copy.deepcopy(C.E.model(C.OURS[m], 'cpu').scene).train()
        aug, clean = table('aug.npz', m), table('clean.npz', m)
        fixed = np.flatnonzero(clean['source'] == 'arkit')[::8].tolist() + np.flatnonzero(clean['source'] == 'hypersim')[::4].tolist()
        x, old = clean['x'][fixed], clean['old'][fixed]
        pools = {s: np.flatnonzero(aug['source'] == s) for s in ('arkit', 'hypersim')}
        for lr in (2e-5, 1e-4):
            net = copy.deepcopy(head)
            shadow = copy.deepcopy(head)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.05)
            rng, track, smooth = np.random.default_rng(0), [], []
            for step in range(3000):
                i = draw(aug, rng, 8, pools)
                loss = loss_of(net(aug['x'][i]), aug, i, False)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                with torch.no_grad():
                    for a, b in zip(shadow.parameters(), net.parameters()):
                        a.lerp_(b, .001)
                    d = net(x) - old
                    track.append([float((d[:, 0] + d[:, 1]).mean()), float(d[:, 0].mean()), float(d[:, 1].mean())])
                    if step % 20 == 0:
                        e = shadow(x) - old
                        smooth.append(float((e[:, 0] + e[:, 1]).mean()))
            t = np.array(track)[1000:]
            z = t[:, 0] - t[:, 0].mean()
            lag = [float((z[k:] * z[:len(z) - k]).mean() / (z ** 2).mean()) for k in (1, 10, 50, 200)]
            print(m, 'lr %.0e: lean wanders sd %.4f (size output %.4f, focal output %.4f), range %.3f; same after 1/10/50/200 steps %s; running average sd %.4f' % (
                lr, t[:, 0].std(), t[:, 1].std(), t[:, 2].std(), np.ptp(t[:, 0]), np.round(lag, 2), np.std(smooth[50:])), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
