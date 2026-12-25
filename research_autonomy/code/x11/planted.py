"""Planted problems of Stage 1a (SPEC section 8): a quadratic loss whose right groups are known, and four separate small nets hidden in one net of the full width."""
import math
from itertools import permutations
from typing import NamedTuple

import torch

import coupling
import grouping
from cost import Meter
from data import Data, Images, features, rng
from engine import GPUS, Setting, Trainer
from net import Shape, Weights
from team import InTurn


# ---- quadratic loss e^T H e / 2

def clustered(home: torch.Tensor, inside: float, between: float) -> torch.Tensor:
    """H with ones on the diagonal; home[i] = hidden cluster of weight i."""
    return torch.where(home[:, None] == home, inside, between).double().fill_diagonal_(1)


def cycles(H: torch.Tensor, label: torch.Tensor, cut: float = 100.) -> tuple[torch.Tensor, int]:
    """All groups solve their own block exactly, at the same time; the changes are added with the best single damping. Returns the spectrum of one cycle (its last over its first value is the condition number)
    and the cycles that make the worst start error `cut` times smaller, in the length sqrt(e^T H e)."""
    blocks = torch.where(label[:, None] == label, H, 0.); L = torch.linalg.cholesky(blocks); half = torch.linalg.solve_triangular(L, H, upper=False)
    M = torch.linalg.solve_triangular(L, half.T, upper=False); value, vector = torch.linalg.eigh((M+M.T)/2); damp = 2/(value[0]+value[-1])
    worst = torch.linalg.solve_triangular(L.T, vector[:, [0, -1]], upper=True); size = lambda e: float((e@H@e).sqrt()); e = sum(v/size(v) for v in worst.T); goal, n = size(e)/cut, 0
    while size(e) > goal and n < 10000:
        change = torch.zeros_like(e)
        for g in range(int(label.max())+1):
            own = torch.nonzero(label == g).flatten(); change[own] = torch.linalg.solve(H[own][:, own], (H@e)[own])
        e = e-damp*change; n += 1
    return value, n


# ---- the planted net

class Net(NamedTuple):
    data: Data                  # one row = four images side by side, one for each small net
    shape: Shape
    mask: Weights               # 1 for links inside a small net, 0 between them
    home: torch.Tensor          # layers x units: which small net a unit belongs to


def planted_net(images: Images, seed: int, width: int) -> Net:
    """Four nets of a quarter of the width: own image order, own random map, own 10 outputs, neurons shuffled in every trained layer."""
    k = width//GPUS; shape = Shape(width=width, heads=GPUS); device = images.pixels.device; X, T = [], []
    for h in range(GPUS):
        d = features(images, f'{seed} net {h}', k); turn = rng(seed, f'images of net {h}'); at, order = 0, []
        for n in images.sizes:
            order.append(at+torch.randperm(n, generator=turn)); at += n
        order = torch.cat(order).to(device); X.append(d.x[order]); T.append(d.t[order])
    home = torch.stack([torch.randperm(width, generator=rng(seed, f'neurons of layer {l}')) % GPUS for l in range(shape.layers)]).to(device); below = torch.cat([(torch.arange(width, device=device)//k)[None], home])
    mask = Weights(shape, torch.ones(shape.size, device=device, dtype=images.pixels.dtype))
    for l in range(shape.layers):
        mask.W[l].copy_(home[l][:, None] == below[l])
    mask.U.copy_((home[-1][:, None] == torch.arange(GPUS, device=device)).repeat_interleave(shape.classes, 1))
    return Net(Data(torch.cat(X, 1), torch.cat(T, 1), images.sizes), shape, mask, home)


def right(labels: torch.Tensor, home: torch.Tensor, live: torch.Tensor) -> tuple[float, int]:
    """Share of the live units that sit in the group of their own net, with the best one-to-one naming of the groups; and the number of live units."""
    common = torch.bincount((labels*GPUS+home)[live], minlength=GPUS**2).view(GPUS, GPUS).tolist(); n = int(live.sum())
    return (max(sum(common[g][p[g]] for g in range(GPUS)) for p in permutations(range(GPUS)))/n if n else math.nan), n


class PlantedRun(Trainer):
    """A run of the planted net that writes down how many live units the found groups put right."""

    def __init__(self, setting: Setting, net: Net, sizes: dict, both: bool = False):
        super().__init__(setting, net.data, net.shape, mask=net.mask, sizes=sizes); self.home, self.both, self.found = net.home, both, {}

    def report(self, c: coupling.Coupling, labels: torch.Tensor) -> dict:
        share, live = right(labels, self.home.gather(1, self.unit), (c.q.sum(1) > 0).view(labels.shape)); return {'right': share, 'live': live}

    def look(self, when: str) -> None:
        """The code check: both kinds of coupling measured now, not charged, at the plain size and with 4 times more draws; stage1.MORE_DRAWS_DECIDE says which of the two decides."""
        home = self.home.gather(1, self.unit)
        for kind in ('block', 'move'):
            for times in (1, 4):
                c = coupling.measure(kind, self.sizes[kind].times(times), self.w, self.move, self.data, rng(self.s.seed, f'look {kind} {when} {times}'), InTurn(Meter(self.shape, GPUS)))
                labels = grouping.coupled_labels(c.q, self.shape.layers, GPUS, rng(self.s.seed, f'look groups {kind} {when} {times}'))[0]; share = lambda z: float(grouping.inside(c.q, z, GPUS))
                self.found[f'{kind}, {when}, x{times}'] = {**self.report(c, labels), 'inside_found_groups': share(labels), 'inside_right_groups': share(home)}

    def regroup(self) -> None:
        if self.both and self.labels is None:
            self.look('at 2%')
        super().regroup()

    def run(self) -> dict:
        out = super().run()
        if self.both:
            self.look('at the end')
        return out


# ---- the real net with shuffled coupling

class Accounts(Trainer):
    """Writes down the work and the bytes of every round, and the size of every group."""

    def __init__(self, *args, **more):
        super().__init__(*args, **more); self.rounds, self.group_sizes, self.first = set(), set(), None

    def books(self) -> dict:
        return {**{f'u of {k}': v/self.meter.unit for k, v in self.meter.madds.items()}, **{f'MB of {k}': v/1e6 for k, v in self.meter.sent.items()}}

    def start(self) -> None:
        super().start(); self.first = self.books()

    def group_round(self) -> None:
        old = self.books(); super().group_round(); new = self.books(); self.rounds.add(tuple((k, round(new[k]-old.get(k, 0.), 6)) for k in sorted(new) if new[k]-old.get(k, 0.) > 1e-9))
        self.group_sizes |= {int((row == g).sum()) for row in self.labels for g in range(GPUS)}


class Shuffled(Accounts):
    """Groups made from the measured coupling after the units were shuffled inside each layer: the same numbers, nothing learnt about who belongs to whom."""
    RANDOM = 200

    def __init__(self, *args, **more):
        super().__init__(*args, **more); self.shuffle = rng(self.s.seed, 'shuffled coupling'); self.shares = []

    def coupled(self, kind: str) -> coupling.Coupling:
        c = super().coupled(kind); n, L = self.shape.width, self.shape.layers; self.true = c.q
        o = torch.cat([l*n+torch.randperm(n, generator=self.shuffle) for l in range(L)]).to(self.device); mix = lambda x: x[o][:, o]
        return coupling.Coupling(mix(c.q), [mix(x) for x in c.halves], [mix(x) for x in c.raw])

    def report(self, c: coupling.Coupling, labels: torch.Tensor) -> dict:
        g = rng(self.s.seed, f'random splits {len(self.shares)}'); L, n = labels.shape; usual = torch.cat([grouping.inside(self.true, grouping.random_labels(L, n, GPUS, g, self.device), GPUS)[None] for _ in range(self.RANDOM)]).double()
        share = lambda q: float(grouping.inside(q, labels, GPUS)); self.shares.append({'u': self.meter.u, 'true_coupling_inside': share(self.true), 'random_mean': float(usual.mean()), 'random_spread': float(usual.std()),
                            'spreads_away': (share(self.true)-float(usual.mean()))/float(usual.std()), 'shuffled_coupling_inside': share(c.q)}); return {}
