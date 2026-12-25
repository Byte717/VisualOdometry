"""Save points of ordinary training, single rounds from them (Stage 1b) and the drawn coupling against its exact values (Stage 1c); SPEC section 8.
Units keep their order of the start of the run everywhere here, so groups found at one save point can be counted at the next."""
import math

import torch

import coupling
import grouping
from cost import Meter
from data import Data, Stream, rng
from engine import BATCH, GPUS, Setting, Trainer
from leaders import Pool, swapped
from net import BrokenDown, Shape, Weights, forward, loss, probabilities
from team import InTurn

RATE = 1e-3
LAYERED = 'LY'
RANDOM_DRAWS = 5
MATCHED_DRAWS = 2               # arm RI, for the report only: random partners, idle units placed as in the coupling groups
UNITS = 16                      # live units per found group that are held against the exact values


class Given:
    """Hands out fixed images in place of the image order of the run: one row per GPU."""

    def __init__(self, rows: torch.Tensor):
        self.rows = rows

    def take(self, gpus: int, count: int) -> torch.Tensor:
        if gpus != len(self.rows) or count > self.rows.shape[1]:
            raise ValueError('not enough images were set aside')
        return self.rows[:, :count]


def pushes(w: Weights, move: Weights, spans: list, a: list) -> torch.Tensor:
    """Jacobian of the outputs times each group's own move: groups x images x outputs. a: activations from net.forward."""
    out = []
    for span in spans:
        da = torch.zeros_like(a[0])
        for l, (s, e) in enumerate(span):
            dz = da@w.W[l].T; dz[:, s:e] += a[l]@move.W[l, s:e].T+move.b[l, s:e]; da = dz*(a[l+1] > 0)
        s, e = span[-1]; out.append(da@w.U+a[-1][:, s:e]@move.U[s:e])
    return torch.stack(out)


def between(q: torch.Tensor, labels: torch.Tensor) -> list[float]:
    """Mean coupling of the units of two groups, for the 6 pairs of groups."""
    member = torch.nn.functional.one_hot(labels.flatten(), GPUS).to(q); mean = (member.T@(q@member))/(member.sum(0)[:, None]*member.sum(0)); i, j = torch.triu_indices(GPUS, GPUS, 1, device=q.device); return mean[i, j].tolist()


def extra_of_pairs(q: torch.Tensor, label: torch.Tensor) -> tuple[float, float]:
    """Extra share for a few units: (against the share that random groups of these sizes get, 4 x share - 1 as written in the SPEC). For all units both are the same. nan without two groups or without a total above zero."""
    off = ~torch.eye(len(q), dtype=torch.bool, device=q.device); same = (label[:, None] == label) & off; chance = float(same.sum()/off.sum().clamp_min(1)); total = float(q[off].sum())
    if not 0 < chance < 1 or not total > 0:
        return math.nan, math.nan
    share = float(q[same].sum())/total; return share/chance-1, GPUS*share-1


class Bench:
    """Ordinary training of one seed with its save points, and one net that is put back to a save point before every measurement and every round."""

    def __init__(self, data: Data, seed: int, scale):
        self.scale, self.seed, self.shape = scale, seed, Shape(width=data.x.shape[1]); n, device = data.sizes[0], data.x.device; last = scale.points[-1]
        run = Trainer(Setting('OR', seed, RATE, last), data, self.shape); marks, self.states = {}, {}
        for step in range(1, last+1):
            run.ordinary()
            if any(step == p-H for p in scale.points for H in scale.H):
                marks[step] = run.w.flat.clone()
            if step in scale.points:
                self.states[step] = {'done': run.done, 'w': run.w.flat.clone(), 'm': run.m.flat.clone(), 'v': run.v.flat.clone(), 'moves': {H: run.w.flat-marks[step-H] for H in scale.H}}
        order = torch.randperm(n, generator=rng(seed, 'images kept for the loss')).to(device); self.free = n-scale.test
        self.data = Data(data.x[order], data.t[order], (self.free, scale.test, 0))              # coupling and rounds take images from the first part only
        self.net = Trainer(Setting('R1', seed, RATE, last, version='V3', report=False), self.data, self.shape, sizes=scale.sizes); self.places = self.net.unit

    def put(self, point: int, H: int, arm: str = 'R1') -> Trainer:
        t, s = self.net, self.states[point]; t.s.arm, t.s.H, t.labels, t.spans, t.unit, t.done = arm, H, None, None, self.places, s['done']
        t.w, t.m, t.v, t.move = (Weights(self.shape, x.clone()) for x in (s['w'], s['m'], s['v'], s['moves'][H])); t.early = t.w.zeros(); return t

    def loss(self, w: Weights) -> float:
        x, y = self.data.x[self.free:], self.data.t[self.free:]; return sum(float(loss(forward(w, i)[1], j, self.shape))*len(i) for i, j in zip(x.split(4096), y.split(4096)))/len(x)

    # ---- coupling

    def measure(self, point: int, kind: str, H: int, times: int, purpose: str) -> tuple[coupling.Coupling, torch.Tensor]:
        """The coupling at a save point (move: the change of the last H ordinary steps), and images that its pool did not hold."""
        t = self.put(point, H); size = self.scale.sizes[kind].times(times); g = rng(self.seed, f'{purpose} {point} {kind} {H} {times}'); pool = torch.randperm(self.free, generator=torch.Generator().set_state(g.get_state()))
        others = pool[size.images:size.images+self.scale.other].to(t.device)
        if len(others) < self.scale.other:
            raise ValueError('not enough images outside the pool')
        return coupling.measure(kind, size, t.w, t.move, self.data, g, InTurn(Meter(self.shape, GPUS))), others

    def judged(self, point: int, kind: str, H: int, times: int) -> dict:
        """Stage 1c at one save point: do the halves find the same clumps, and do 64 units show them in the exact values on other images?"""
        c, others = self.measure(point, kind, H, times, 'judge'); L, n = self.shape.layers, self.shape.width; t = self.net; g = rng(self.seed, f'judge groups {point} {kind} {times}')
        halves = grouping.agreement(c, L, GPUS, g); label = grouping.coupled_labels(c.q, L, GPUS, g)[0].flatten(); live = (c.halves[0].sum(1) > 0) & (c.halves[1].sum(1) > 0); per_group = [int((live & (label == k)).sum()) for k in range(GPUS)]
        pick = [torch.nonzero(live & (label == k)).flatten() for k in range(GPUS)]; units = torch.cat([p[torch.randperm(len(p), generator=g)[:UNITS].to(p.device)] for p in pick])
        x = self.data.x[others]; exact = coupling.exact_block(t.w, x, units) if kind == 'block' else coupling.exact_move(t.w, t.move, x, units); drawn = sum(c.raw)[units][:, units]/2
        (q, q_written), (e, e_written) = extra_of_pairs(drawn, label[units]), extra_of_pairs(exact.fill_diagonal_(0), label[units])
        return {'own': halves['own'], 'other': halves['other'], 'q64': q, 'exact64': e, 'q64_as_written': q_written, 'exact64_as_written': e_written, 'live_per_group': per_group, 'units': len(units),
                'extra_share': sum(grouping.extra_share(r, label.view(L, n), GPUS) for r in c.raw)/2, 'beyond_strength': sum(grouping.beyond_strength(r, label.view(L, n), GPUS) for r in c.raw)/2}

    def groups(self, final: dict) -> tuple[dict, dict]:
        """The groups of every arm at every save point, {point: {H: {arm: labels}}}, and what the report needs about the coupling.
        final: {kind: {times, until}} from Stage 1c; from `until` on the last groups are kept."""
        S, L, n = self.scale, self.shape.layers, self.shape.width; made = {p: {H: {} for H in S.H} for p in S.points}; notes, last = [], {}; layer = torch.arange(L, device=self.data.x.device)[:, None].expand(L, n)
        for p in S.points:
            chance = {f'R1.{k}': grouping.random_labels(L, n, GPUS, rng(self.seed, f'random groups {p} {k}'), layer.device) for k in range(RANDOM_DRAWS)}
            for H in S.H:
                made[p][H] = {**chance, LAYERED: None}
            for kind, how in final.items():
                for H in S.H if kind == 'move' else S.H[:1]:
                    note = {'point': p, 'kind': kind, 'H': H, 'left_out': how['until'] is not None and p >= how['until']}; notes.append(note)
                    if not note['left_out']:
                        c = self.measure(p, kind, H, how['times'], 'mechanism')[0]; g = rng(self.seed, f'groups {p} {kind} {H}'); old = last.get((kind, H)); mean = lambda f, z: sum(f(r, z, GPUS) for r in c.raw)/2
                        new = {f'CP.{kind}': grouping.coupled_labels(c.q, L, GPUS, g)[0], f'AN.{kind}': grouping.split_labels(c.q, L, GPUS, g)[0]}; found = new[f'CP.{kind}']; idle = (c.q.sum(1) == 0).view(L, n)
                        new |= {f'RI.{kind}.{k}': grouping.same_idle(found, idle, rng(self.seed, f'same idle units {p} {kind} {H} {k}')) for k in range(MATCHED_DRAWS)}
                        note |= {**grouping.agreement(c, L, GPUS, g), 'extra_share': mean(grouping.extra_share, found), 'beyond_strength': mean(grouping.beyond_strength, found), 'inside_layers': mean(grouping.extra_share, layer),
                                 'old_groups': mean(grouping.extra_share, old[f'CP.{kind}']) if old else None, 'idle_per_group': [int((idle & (found == k)).sum()) for k in range(GPUS)], 'between': {k: between(c.q, z) for k, z in {**chance, **new}.items() if not k.startswith('RI')}}
                        last[kind, H] = new; del c
                    for K in S.H if kind == 'block' else (H,):
                        made[p][K] |= last[kind, H]
        return made, {'measurements': notes}

    # ---- rounds

    def images(self, point: int, H: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The images of one round, the same for all arms: for training (exact steps use all, the cut step's pool is the first quarter) and for the leaders."""
        m = min(BATCH, 16*H); rows = Stream(f'{self.seed} round {point} {H}', self.free, self.data.x.device).take(GPUS, H*BATCH+m); return rows[:, :H*BATCH], rows[:, H*BATCH:]

    def ordinary(self, point: int, H: int, rows: torch.Tensor) -> list[float]:
        """Loss drop of H ordinary steps, once on the images of each GPU."""
        drops = []; before = self.loss(Weights(self.shape, self.states[point]['w']))
        for own in rows:
            t = self.put(point, H)
            for h, images in enumerate(own.view(H, BATCH)):
                t.full_step(t.w, t.m, t.v, images, t.done+h+1, RATE, bias=False)
            drops.append(before-self.loss(t.w))
        return drops

    def one_round(self, point: int, H: int, labels: torch.Tensor | None, exact: bool, rows: tuple) -> dict:
        """One round from a save point; labels None: layer groups. Loss drops: every group alone, all changes added, and after the leader step with one direction per group (cut steps: also with two)."""
        t = self.put(point, H, LAYERED if labels is None else 'R1'); t.s.version, t.two = ('V1', False) if exact else ('V3', True); t.layer_groups() if labels is None else t.set_groups(labels)
        t.move = t.w.zeros(); t.draws['passes'] = rng(self.seed, f'passes {point} {H}'); t.stream = Given(rows[0]); t.local_phase(); floor = t.floor_share()
        first, before = t.w.flat.clone(), self.loss(t.w); moved = Weights(self.shape, first+t.move.flat); drop = lambda w: before-self.loss(w); out = {'added': drop(moved), 'alone': [drop(swapped(t.w, moved, s)) for s in t.spans], **floor}
        for name, two in (('one', False),)+(() if exact else (('two', True),)):
            t.two, t.leaders, t.stream = two, Pool(GPUS, 2 if two else 1), Given(rows[1])
            try:
                alpha = t.lead()
            except BrokenDown:                                      # no number for this round
                out |= {name: math.nan, f'alpha_{name}': [math.nan]*GPUS*(2 if two else 1)}; continue
            t.merge(alpha); out |= {name: drop(t.w), f'alpha_{name}': [round(x, 4) for x in alpha.flatten().tolist()]}; t.w.flat.copy_(first)
        a, o = forward(t.w, self.data.x[self.free:]); p = probabilities(o, self.shape); J = pushes(t.w, t.move, t.spans, a); A = J.flatten(1)@((J-(J*p).sum(-1, keepdim=True))*p).flatten(1).T
        i, j = torch.triu_indices(GPUS, GPUS, 1, device=A.device); out['cross'] = (A[i, j]**2/(A.diagonal()[i]*A.diagonal()[j]).clamp_min(1e-300 if A.dtype == torch.float64 else 1e-38)).tolist(); return out
