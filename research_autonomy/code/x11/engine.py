"""One training run of X11 (SPEC sections 3 to 7): every arm, every version, the same clock of counted work, averaged weights and scoring.
The parts of a round are separate calls (regroup, local_phase, lead, merge), so that single rounds can be studied and four processes can run the same code (team.py)."""
import math
import time
from dataclasses import asdict, dataclass

import torch

import cost
import coupling
import grouping
import leaders
import local
from cost import Meter
from data import Data, Stream, rng
from net import BrokenDown, Shape, Weights, adam, everything, forward, gradients, rate_at, start_weights
from team import InTurn

GPUS, BATCH = 4, 512
START_SHARE, START_IMAGES, START_STEPS, START_RATE = .02, 128, 8, 1e-3
COUPLING_AT = (.02, .10, .25, .50)
OUTER_RATE, OUTER_MOMENTUM = .7, .9
GROUP_ARMS = {'CP': 'coupling', 'CP0': 'coupling', 'R1': 'random', 'R0': 'random', 'R2': 'random', 'LY': 'layer', 'AN': 'split', 'RI': 'matched'}
KIND = {'V1': 'block', 'V2': 'block', 'V3': 'move'}


@dataclass
class Setting:
    arm: str                            # OR, DP, LS, CP, R1, R2, LY, CP0, R0, AN, RI
    seed: int
    rate: float
    budget: float                       # W, in u
    H: int = 32                         # local steps per round (LS and group arms)
    batch: int = BATCH                  # OR and DP: images per step in all; LS: images per GPU and step
    outer: bool = False                 # LS: outer momentum (DiLoCo form)
    version: str = 'V2'                 # group arms: V1, V2, V3
    factor: float = None                # CP0, R0: the fixed factor in place of the leaders
    averages: tuple = (30, 100, 300)    # time constants of the averaged weights, in u
    coupling_times: int = 1             # 4 after the repair step of Stage 1c
    coupling_until: float = math.inf    # u from which on measurements are left out (Stage 1c)
    score_every: float = None           # u between scorings; None: 0.5% of the budget
    report: bool = True                 # record how good the groups are and how well the two halves of the coupling agree (not charged)
    same_images: bool = False           # code check 1 only


class Trainer:
    def __init__(self, setting: Setting, data: Data, shape: Shape = Shape(), team=None, mask: Weights = None, sizes: dict = coupling.SIZES):
        s = self.s = setting; self.data, self.shape, self.mask, self.sizes = data, shape, mask, sizes; device, dtype = data.x.device, data.x.dtype
        if s.arm in GROUP_ARMS and (shape.width % GPUS or (GROUP_ARMS[s.arm] == 'layer' and shape.layers != GPUS)):
            raise ValueError('groups need a width that four divides, layer groups four layers')
        if (s.arm in ('CP0', 'R0')) != (s.factor is not None):
            raise ValueError('CP0 and R0, and only they, need a factor')
        self.meter = team.meter if team else Meter(shape, GPUS); self.team = team or InTurn(self.meter); self.device = device
        self.w = start_weights(shape, s.seed, device, dtype, mask)
        self.m, self.v, self.done = self.w.zeros(), self.w.zeros(), 0           # Adam's averages and the number of updates of every weight
        self.stream = Stream(s.seed, data.sizes[0], device, s.same_images); self.draws = {k: rng(s.seed, k) for k in ('passes', 'random groups', 'coupling', 'grouping', 'report', 'partners')}
        self.two = s.version == 'V3' and s.factor is None; self.leaders = leaders.Pool(GPUS, 2 if self.two else 1)
        self.labels = None; self.spans = None; self.unit = torch.arange(shape.width, device=device).expand(shape.layers, -1).clone()   # unit[l][i]: number at the start of the unit now in place i
        self.move = self.w.zeros(); self.early = self.w.zeros() if self.two else None
        self.means, self.last_entry = None, 0.; self.curve, self.events = [], []; self.best = {}; self.next_score = 0.; self.paused = self.stopped_at = 0.; self.begin = time.perf_counter()

    # ---- clock: seconds of training without scoring and without records for the report

    def seconds(self) -> float:
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        return time.perf_counter()-self.begin-self.paused

    def off_the_clock(self, act):
        """Runs act with the clock stopped; all GPUs start again together."""
        t = self.stopped_at = self.seconds(); out = act()
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        self.team.wait(); self.paused = time.perf_counter()-self.begin-t; return out

    # ---- ordinary, data-parallel and local SGD steps

    @property
    def bias(self) -> bool:
        return self.meter.u < START_SHARE*self.s.budget         # the output biases train in the first 2% of the budget only, in every arm

    def full_step(self, w: Weights, m: Weights, v: Weights, images: torch.Tensor, step: int, rate: float, bias: bool, parallel: bool = False) -> None:
        span = everything(self.shape); g = gradients(w, self.data.x[images], self.data.t[images], span, bias=bias)
        if parallel:                                            # data-parallel in real processes: mean of the four gradients
            flat = self.team._total(torch.cat([k.flatten() for k in g]))/GPUS; g = [p.view(k.shape) for p, k in zip(flat.split([k.numel() for k in g]), g)]
        if self.mask:
            torch._foreach_mul_(g, self.mask.rows(span, bias))
        adam(w.rows(span, bias), g, m.rows(span, bias), v.rows(span, bias), step, rate_at(rate, step))

    def ordinary(self) -> None:
        n = self.s.batch; images = self.stream.take(1, n)[0]; split = self.s.arm == 'DP' and len(self.team.mine) < GPUS; self.done += 1
        if split:
            images = images.view(GPUS, -1)[self.team.mine[0]]
        self.full_step(self.w, self.m, self.v, images, self.done, self.s.rate, self.bias, split)
        self.meter.work('steps', n*cost.step(self.shape, everything(self.shape)))
        if self.s.arm == 'DP':
            self.team.count('gradients', 2*(GPUS-1)*self.shape.size)

    def local_sgd(self, workers: dict, steps: int, batch: int, rate: float, outer: Weights = None) -> None:
        """One round: every GPU trains the whole net on its own images, then the weights are averaged. Adam's averages stay on their GPU."""
        old = self.w.flat.clone(); images = self.stream.take(GPUS, steps*batch).view(GPUS, steps, batch); bias = self.bias
        for r in self.team.mine:
            w, m, v = workers[r]; w.flat.copy_(old)
            for h in range(steps):
                self.full_step(w, m, v, images[r, h], self.done+h+1, rate, bias)
        mean = self.team.total('weights', {r: workers[r][0].flat for r in self.team.mine})/GPUS; self.done += steps
        if outer:                                               # DiLoCo: SGD with Nesterov momentum on the difference
            step = old-mean; outer.flat.mul_(OUTER_MOMENTUM).add_(step); mean = old-OUTER_RATE*(step+OUTER_MOMENTUM*outer.flat)
        self.w.flat.copy_(mean); self.move.flat.copy_(mean-old); self.meter.work('steps', GPUS*steps*batch*cost.step(self.shape, everything(self.shape)))

    def workers(self) -> dict:
        return {r: (self.w.copy(), self.w.zeros(), self.w.zeros()) for r in self.team.mine}

    def start(self) -> None:
        """5.1: 2% of the budget with local SGD, the same weights for all group arms; then Adam's averages are averaged once."""
        workers = self.workers()
        while self.bias:
            self.local_sgd(workers, START_STEPS, START_IMAGES, START_RATE); self.after_merge()
        for k, state in ((1, self.m), (2, self.v)):
            state.flat.copy_(self.team.total('Adam averages', {r: workers[r][k].flat for r in self.team.mine})/GPUS)

    # ---- groups

    def set_groups(self, labels: torch.Tensor) -> int:
        """labels: layers x units in their present places. The units are put in the order of their groups, so that a group is one piece of every layer. Returns how many units changed their GPU."""
        moved = 0
        if self.labels is not None:
            labels = grouping.same_names(labels, self.labels, GPUS); moved = self.team.move_units('Adam averages', [self.m, self.v], self.labels, labels)
            if moved:
                self.leaders.forget_names()
        order = labels.argsort(dim=1, stable=True); self.unit = self.unit.gather(1, order); self.w, self.m, self.v, self.move = (x.permuted(order) for x in (self.w, self.m, self.v, self.move))
        self.means = [x.permuted(order) for x in self.means] if self.means else None
        self.mask = self.mask.permuted(order) if self.mask else None; k = self.shape.width//GPUS
        self.labels = labels.gather(1, order); self.spans = [[(g*k, (g+1)*k)]*self.shape.layers for g in range(GPUS)]; return moved

    def layer_groups(self) -> None:
        n, L = self.shape.width, self.shape.layers; self.labels = torch.arange(L, device=self.device)[:, None].expand(L, n)
        self.spans = [[(0, n) if l == g else (0, 0) for l in range(L)] for g in range(GPUS)]

    def coupled(self, kind: str) -> coupling.Coupling | None:
        return coupling.measure(kind, self.sizes[kind].times(self.s.coupling_times), self.w, self.move, self.data, self.draws['coupling'], self.team)

    def regroup(self) -> None:
        """Measures the coupling if the arm needs it, makes new groups and moves the units. Groups are made on GPU 0 and sent to all."""
        way, L, n = GROUP_ARMS[self.s.arm], self.shape.layers, self.shape.width; note = {'u': self.meter.u, 'updates': self.done}; self.events.append(note)
        if way == 'random':
            note['units_that_changed_gpu'] = self.set_groups(grouping.random_labels(L, n, GPUS, self.draws['random groups'], self.device)); return
        c = self.coupled(KIND[self.s.version]); make = grouping.split_labels if way == 'split' else grouping.coupled_labels
        answer = torch.zeros(L*n+1, dtype=torch.float64, device=self.device)
        if self.team.leads:
            labels, work = make(c.q, L, GPUS, self.draws['grouping'])
            if way == 'matched':                                # arm RI (Amendment 1): measures and pays like CP, then the units with a signal change places at random
                labels = grouping.same_idle(labels, (c.q.sum(1) == 0).view(L, n), self.draws['partners'])
            answer[:-1] = labels.flatten(); answer[-1] = work
        answer = self.team.from_first('coupling', answer); labels = answer[:-1].long().view(L, n); self.meter.work('grouping', float(answer[-1]))
        if self.s.report:
            note |= self.off_the_clock(lambda: self.report(c, labels) if self.team.leads else {})
        del c; note['units_that_changed_gpu'] = self.set_groups(labels)

    def report(self, c: coupling.Coupling, labels: torch.Tensor) -> dict:
        """How good the groups and the measure are; off the clock and not charged, like scoring."""
        idle = (c.q.sum(1) == 0).view(labels.shape)
        return {'extra_share': [grouping.extra_share(r, labels, GPUS) for r in c.raw], 'beyond_strength': [grouping.beyond_strength(r, labels, GPUS) for r in c.raw],
                'dead_units_per_group': [int((idle & (labels == g)).sum()) for g in range(GPUS)], 'halves': grouping.agreement(c, len(labels), GPUS, self.draws['report'])}

    # ---- one round

    def local_phase(self) -> None:
        """5.4 and 5.5: every group trains alone from the shared weights; then all moves are sent to all. Fills self.move (and self.early)."""
        s, cut, H = self.s, self.s.version != 'V1', self.s.H; layered = GROUP_ARMS[s.arm] == 'layer'; pool = H*BATCH//4
        images = self.stream.take(GPUS, pool) if cut else self.stream.take(GPUS, H*BATCH).view(GPUS, H, BATCH)
        order = torch.cat([torch.randperm(pool, generator=self.draws['passes']) for _ in range(4)]).view(H, BATCH).to(self.device) if cut else None; self.at_floor = []
        for r in self.team.mine:
            span = self.spans[r]; args = (self.w, self.data, images[r]); grads = local.exact(*args, span) if not cut else (local.cut_layer if layered else local.Cut)(*args, order, span)
            move, early = local.train(self.w, self.m, self.v, span, grads, H, self.done, s.rate, max(1, H//4) if self.two else 0, self.mask)
            torch._foreach_copy_(self.move.rows(span), move); self.at_floor += [grads.at_floor/(H*BATCH)] if cut and not layered else []
            if self.two:
                torch._foreach_copy_(self.early.rows(span), early)
        self.done += H; self.charge_local(cut, layered, pool)
        for part in [self.move]+([self.early] if self.two else []):
            self.team.share('moves', part, self.spans)

    def charge_local(self, cut: bool, layered: bool, pool: int) -> None:
        H, shape = self.s.H, self.shape
        for g, span in enumerate(self.spans):
            if layered and cut:
                self.meter.work('pool', pool*g*shape.width**2); self.meter.work('steps', H*BATCH*cost.step(shape, span, first=g))
            elif cut:
                self.meter.work('pool', pool*cost.pool_pass(shape, span)); self.meter.work('steps', H*BATCH*cost.cut_step(shape, span))
            else:
                self.meter.work('steps', H*BATCH*cost.step(shape, span))

    def lead(self) -> torch.Tensor:
        """5.6: one factor per group and direction."""
        if self.s.factor is not None:
            return torch.full((GPUS, self.leaders.k), self.s.factor, dtype=torch.float64)
        m, k = min(BATCH, 16*self.s.H), self.leaders.k*GPUS; images = self.stream.take(GPUS, m); part = {}
        moved = [Weights(self.shape, self.w.flat+x.flat) for x in ([self.early] if self.two else [])+[self.move]]
        for r in self.team.mine:
            A, b = leaders.statistics(self.w, moved, self.spans, self.data.x[images[r]], self.data.t[images[r]]); part[r] = torch.cat([A.flatten(), b])
        total = self.team.total('leaders', part)/(GPUS*m); self.meter.work('leaders', GPUS*m*cost.leader(self.shape, k))
        self.leaders.add(total[:-k].view(k, k), total[-k:], GPUS*m); return self.leaders.solve()

    def merge(self, alpha: torch.Tensor) -> None:
        """5.7: every group's move, times its factor, is added to the shared weights. self.move keeps the moves as they were trained."""
        a = alpha.to(self.w.flat)[self.labels]                  # layers x units x directions
        for part, factor in ((self.move, a[..., -1]),)+(((self.early, a[..., 0]-a[..., 1]),) if self.two else ()):
            self.w.W.addcmul_(factor[..., None], part.W); self.w.b.addcmul_(factor, part.b); self.w.U.addcmul_(factor[-1][:, None], part.U)

    def group_round(self) -> None:
        self.local_phase(); alpha = self.lead(); floor = self.floor_share() if self.s.factor is None else {}; self.merge(alpha)
        if self.s.factor is None:
            self.events.append({'u': self.meter.u, 'alpha': [round(x, 4) for x in alpha.flatten().tolist()], 'clipped': leaders.clipped(alpha), **floor})

    def floor_share(self) -> dict:
        """For the report: share of the images that the floor of the cut step stopped in this round, mean over the groups of this process. Nothing for exact steps and layer groups."""
        return {'at_floor': round(float(sum(self.at_floor))/len(self.at_floor), 5)} if self.at_floor else {}

    # ---- save points (Stage 1b): weights, Adam's averages and the last move, units in their order at the start of the run

    def state(self) -> dict:
        back = self.unit.argsort(1); return {'done': self.done, **{k: getattr(self, k).permuted(back).flat for k in ('w', 'm', 'v', 'move')}}

    def load(self, state: dict) -> None:
        """Only into a fresh Trainer of the same seed, before it has groups."""
        if self.labels is not None or self.done:
            raise RuntimeError('load needs a fresh Trainer')
        self.done = state['done']
        for k in ('w', 'm', 'v', 'move'):
            getattr(self, k).flat.copy_(state[k])

    # ---- averaged weights and scoring

    def after_merge(self) -> None:
        """A new entry in the averaged weights, then a scoring if one is due. The averages begin as a copy of the first merged weights at or after 32 u, in every arm."""
        now = self.meter.u
        if self.means is None or self.last_entry < 32:
            self.means = [self.w.copy() for _ in self.s.averages]
        else:
            for tau, mean in zip(self.s.averages, self.means):
                mean.flat.lerp_(self.w.flat, 1-math.exp(-(now-self.last_entry)/tau))
        self.last_entry = now; every = self.s.score_every or .005*self.s.budget
        if now >= self.next_score:
            self.next_score = (math.floor(now/every)+1)*every; self.off_the_clock(self.score)

    def accuracy(self, w: Weights, a: int, b: int) -> float:
        shape = self.shape; o = torch.cat([forward(w, x)[1] for x in self.data.x[a:b].split(5000)]).view(b-a, shape.heads, shape.classes)
        return float((o.argmax(-1) == self.data.t[a:b].view(o.shape).argmax(-1)).double().mean())

    def score(self) -> None:
        n, a, b = self.data.sizes; now = self.meter.u; devA = [self.accuracy(w, n, n+a) for w in self.means]; devB = [self.accuracy(w, n+a, n+a+b) for w in self.means]
        self.curve.append({'u': now, 'updates': self.done, 'seconds': self.stopped_at, 'devA': devA, 'devB': devB})
        for tau, w, acc in zip(self.s.averages, self.means, devA):
            if now <= self.s.budget and acc > self.best.get(tau, (-1,))[0]:
                self.best[tau] = (acc, w.copy())

    # ---- a whole run

    def run(self) -> dict:
        self.begin = time.perf_counter(); self.paused = 0.
        try:
            self.train()
        except BrokenDown as why:                               # what it reached before counts, the rest is missed
            self.events.append({'u': self.meter.u, 'broken_down': str(why)})
        return {'setting': asdict(self.s), 'u': self.meter.u, 'updates': self.done, 'seconds': self.seconds(), **self.meter.summary(), 'curve': self.curve, 'events': self.events}

    def train(self) -> None:
        s = self.s; W = s.budget
        if s.arm in ('OR', 'DP'):
            entry = 32.
            while self.meter.u < W:
                self.ordinary()
                if self.meter.u >= entry-1e-9:
                    entry += 32; self.after_merge()
        elif s.arm == 'LS':
            workers = self.workers(); outer = self.w.zeros() if s.outer else None
            while self.meter.u < W:
                self.local_sgd(workers, s.H, s.batch, s.rate, outer); self.after_merge()
        elif s.arm in GROUP_ARMS:
            self.start(); measured = 0
            if s.arm == 'LY':
                self.layer_groups()
            while self.meter.u < W:
                due = sum(self.meter.u >= f*W for f in COUPLING_AT)
                if s.arm == 'R2':
                    self.regroup()
                elif s.arm != 'LY' and due > measured:
                    if self.meter.u < s.coupling_until:
                        self.regroup()
                    else:
                        self.events.append({'u': self.meter.u, 'left_out': True})
                measured = due; self.group_round(); self.after_merge()
        else:
            raise ValueError(f'unknown arm {s.arm}')


def work_to_target(curve: list, column: str, average: int, target: float, budget: float) -> float | None:
    """First crossing at two scorings in a row, linearly interpolated; None if the target is missed within the budget."""
    for i, (now, after) in enumerate(zip(curve, curve[1:])):
        if now[column][average] >= target <= after[column][average]:
            u = now['u']
            if i:
                old = curve[i-1]; low = old[column][average]; u = old['u']+(target-low)/(now[column][average]-low)*(u-old['u'])
            return u if u <= budget else None
    return None
