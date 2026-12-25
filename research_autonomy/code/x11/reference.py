"""Whole runs and the coupling computed a second time, for use after every change of the engine. Written from SPEC.md by the independent code reviewer (2026-12-23) and taken over with limits added.
Nothing here may be copied from the engine, or a fault would sit in both. Units keep their first order, a group is a mask, and every gradient is automatic differentiation of the loss as written in SPEC 5.4, in the cut step with the floor of Amendment 1 (A3).
Taken from the code under test: start weights, features and labels of the images, the numbers behind a seed, the group labels, and the work and bytes charged for coupling and grouping (check 5 counts those).
usage: python reference.py all | coupling | V1 V2 V3 long floor short R2 LY1 LY2 LY3 RI2 CP2 CP3 R0 OR ORsmall ORbig LS LSouter LSwide      tiny 64-bit nets, made-up images, one CPU thread is enough"""
import itertools
import math
import sys
import time

import torch

import coupling
import data
from checks import DOUBLE, tell
from cost import Meter
from engine import Setting, Trainer
from net import Shape, Weights
from team import InTurn

G, B = 4, 512
CASES = {
    'V1': dict(arm='R1', version='V1', H=8, rate=1e-3, budget=420), 'V2': dict(arm='R1', version='V2', H=8, rate=3e-3, budget=500), 'V3': dict(arm='R1', version='V3', H=8, rate=3e-3, budget=500),
    'long': dict(arm='R1', version='V3', H=32, rate=1e-3, budget=500), 'floor': dict(arm='R1', version='V2', H=32, rate=1e-2, budget=450), 'short': dict(arm='R1', version='V2', H=2, rate=3e-3, budget=300), 'R2': dict(arm='R2', version='V3', H=8, rate=3e-3, budget=400),
    'LY1': dict(arm='LY', version='V1', H=8, rate=1e-3, budget=300), 'LY2': dict(arm='LY', version='V2', H=8, rate=1e-3, budget=300), 'LY3': dict(arm='LY', version='V3', H=8, rate=1e-3, budget=300),
    'RI2': dict(arm='RI', version='V2', H=8, rate=3e-3, budget=500), 'CP2': dict(arm='CP', version='V2', H=8, rate=3e-3, budget=500), 'CP3': dict(arm='CP', version='V3', H=8, rate=3e-3, budget=500), 'R0': dict(arm='R0', version='V3', H=8, rate=3e-3, budget=400, factor=.5),
    'OR': dict(arm='OR', rate=3e-3, budget=400, batch=512), 'ORsmall': dict(arm='OR', rate=3e-3, budget=100, batch=128), 'ORbig': dict(arm='OR', rate=3e-3, budget=1600, batch=2048),
    'LS': dict(arm='LS', H=8, rate=3e-3, budget=400, batch=128), 'LSouter': dict(arm='LS', H=8, rate=3e-3, budget=400, batch=128, outer=True), 'LSwide': dict(arm='LS', H=8, rate=3e-3, budget=400, batch=512)}


class Order:
    """The image order of a seed."""

    def __init__(s, seed, n):
        s.g, s.n, s.left = data.rng(seed, 'images'), n, []

    def take(s, k):
        while len(s.left) < k:
            s.left += torch.randperm(s.n, generator=s.g).tolist()
        out, s.left = s.left[:k], s.left[k:]; return torch.tensor(out)


def adam(p, g, m, v, k, r, masks):
    for q, h, a, b, z in zip(p, g, m, v, masks):
        if z is not None:
            a1 = .9*a+.1*h; b1 = .999*b+.001*h*h; step = r*(a1/(1-.9**k))/((b1/(1-.999**k)).sqrt()+1e-8)
            q.copy_(torch.where(z, q-step, q)); a.copy_(torch.where(z, a1, a)); b.copy_(torch.where(z, b1, b))


def cross_entropy(o, y):
    return -(y*(o-torch.logsumexp(o, 1, keepdim=True))).sum(1).mean()


def rate(r, k):
    return r*min(1., k/100)


class Run:
    """p, m, v = [W0..W3 (row = unit), b0..b3, output weights, output biases]."""

    def __init__(s, t, d, setting):
        n, L, C = t.shape.width, t.shape.layers, t.shape.outputs; s.n, s.L, s.C, s.cfg, s.x, s.t, s.sizes = n, L, C, setting, d.x, d.t, d.sizes
        s.p = lists(t.w); s.m = [torch.zeros_like(q) for q in s.p]; s.v = [torch.zeros_like(q) for q in s.p]; s.k = 0; s.u = s.bytes = s.next = s.last = 0.; s.means = None; s.curve, s.alphas, s.history, s.low, s.floor = [], [], [], [], []
        s.stream, s.passes = Order(setting.seed, d.sizes[0]), data.rng(setting.seed, 'passes'); s.per = L*n*n+n*C+n*C+(L-1)*n*n+L*n*n+n*C; s.unit = 512*s.per; s.numbers = L*n*(n+1)+(n+1)*C; s.far_moves = 0.

    # ---- the net

    def out(s, p, x):
        for l in range(s.L):
            x = torch.relu(x@p[l].T+p[s.L+l])
        return x@p[2*s.L]+p[2*s.L+1]

    def grad(s, p, rows):
        q = [z.detach().clone().requires_grad_() for z in p]; return list(torch.autograd.grad(cross_entropy(s.out(q, s.x[rows]), s.t[rows]), q))

    def everything(s, bias):
        return [torch.ones_like(q, dtype=torch.bool) for q in s.p[:-1]]+[torch.ones_like(s.p[-1], dtype=torch.bool) if bias else None]

    def own(s, labels, g):
        M = [(labels[l] == g) for l in range(s.L)]; return [z[:, None].expand(s.n, s.n) for z in M]+M+[M[-1][:, None].expand(s.n, s.C), None]

    # ---- averages and scoring

    def merged(s):
        if s.means is None or s.last < 32:
            s.means = [[q.clone() for q in s.p] for _ in s.cfg.averages]
        else:
            for tau, mean in zip(s.cfg.averages, s.means):
                w = 1-math.exp(-(s.u-s.last)/tau); [a.copy_((1-w)*a+w*q) for a, q in zip(mean, s.p)]
        s.last = s.u; every = s.cfg.score_every or s.cfg.budget/200
        if s.u >= s.next:
            while s.next <= s.u:
                s.next += every
            n, a, b = s.sizes; score = lambda p, i, j: float((s.out(p, s.x[i:j]).argmax(1) == s.t[i:j].argmax(1)).double().mean()); s.curve.append((s.u, [score(p, n, n+a) for p in s.means]+[score(p, n+a, n+a+b) for p in s.means]))

    # ---- whole-net arms

    def fresh(s):
        return [([q.clone() for q in s.p], [torch.zeros_like(q) for q in s.p], [torch.zeros_like(q) for q in s.p]) for _ in range(G)]

    def local_sgd(s, work, H, batch, r, outer=None):
        old = [q.clone() for q in s.p]; rows = s.stream.take(G*H*batch).view(G, H, batch); masks = s.everything(s.u < .02*s.cfg.budget)
        for g, (p, m, v) in enumerate(work):
            [q.copy_(o) for q, o in zip(p, old)]
            for h in range(H):
                adam(p, s.grad(p, rows[g, h]), m, v, s.k+h+1, rate(r, s.k+h+1), masks)
        mean = [sum(w[0][i] for w in work)/G for i in range(len(old))]; s.k += H
        if outer is not None:                                   # DiLoCo: Nesterov momentum on the averaged change
            for i, (o, a) in enumerate(zip(old, mean)):
                outer[i] = .9*outer[i]+(a-o); mean[i] = o+.7*((a-o)+.9*outer[i])
        s.p = mean; s.move = [a-o for a, o in zip(mean, old)]; s.u += G*H*batch*s.per/s.unit; s.bytes += 2*(G-1)/G*4*s.numbers

    # ---- groups

    def steps(s, gradient, z, H, early, r):
        """H Adam steps on the units of one group."""
        p, m, v = ([q.clone() for q in x] for x in (s.p, s.m, s.v)); first = None
        for h in range(H):
            adam(p, gradient(p, h), m, v, s.k+h+1, rate(r, s.k+h+1), z)
            if h+1 == early:
                first = [a-b for a, b in zip(p, s.p)]
        return p, m, v, z, first

    def cut(s, labels, g, pool, order):
        """Gradient of the loss written in 5.4: what the other groups do is stored, the correction term stands for the layers above. Amendment 1: the loss of an image, both parts together, is never below 0."""
        L = s.L; x, y, W0 = s.x[pool], s.t[pool], s.p; M = [(labels[l] == g) for l in range(L)]; push = [torch.zeros(len(pool), s.n, dtype=DOUBLE, requires_grad=True) for _ in range(L)]; a, act = x, [x]
        for l in range(L):
            a = torch.relu(a@W0[l].T+W0[L+l]+push[l]); act.append(a)
        o0 = a@W0[2*L]+W0[2*L+1]; d = torch.autograd.grad(-(y*o0.log_softmax(1)).sum(), push); act = [z.detach() for z in act]; o0 = o0.detach(); rest = [(d[l+1]*(~M[l+1]))@W0[l+1] for l in range(L-1)]

        def gradient(p, h):
            j = order[h]; q = [k.detach().clone().requires_grad_() for k in p]; mine, extra = None, 0.
            for l in range(L):
                before = act[l][j] if l == 0 else torch.where(M[l-1], mine, act[l][j]); mine = torch.relu(before@q[l].T+q[L+l])
                if l < L-1:
                    extra = extra+(rest[l][j]*(mine-act[l+1][j])*M[l]).sum(1)
            o = o0[j]+(mine*M[-1])@q[2*L]-(act[L][j]*M[-1])@W0[2*L]; each = torch.logsumexp(o, 1)-(y[j]*o).sum(1)+extra; low = each < 0; s.low.append(low.double().mean().item()); loss = torch.where(low, 0., each).mean(); got = torch.autograd.grad(loss, q, allow_unused=True); return [torch.zeros_like(a) if b is None else b for a, b in zip(q, got)]
        return gradient

    def group_round(s, labels):
        c, H, n, C, L = s.cfg, s.cfg.H, s.n, s.C, s.L; cut = c.version != 'V1'; two = c.version == 'V3' and c.factor is None; early = max(1, H//4); layered = c.arm == 'LY'; size = H*B//4 if cut else H*B
        rows = s.stream.take(G*size).view(G, size); order = torch.cat([torch.randperm(size, generator=s.passes) for _ in range(4)]).view(H, B) if cut else None; got = []
        for g in range(G):
            images = rows[g].view(H, B) if not cut else rows[g][order]; gradient = s.cut(labels, g, rows[g], order) if cut and not layered else lambda p, h: s.grad(p, images[h]); got.append(s.steps(gradient, s.own(labels, g), H, early, c.rate))
            q = [int((labels[l] == g).sum()) for l in range(L)]; low = min(l for l in range(L) if q[l]); full, back = L*n*n+n*C, n*C+(L-1)*n*n
            if not cut:
                s.u += H*B*(full+n*C+(L-1-low)*n*n+sum(q)*n+q[-1]*C)/s.unit
            elif layered:
                s.u += (size*g*n*n+H*B*((L-g)*n*n+n*C+n*C+(L-1-g)*n*n+n*n+q[-1]*C))/s.unit
            else:
                s.u += (size*(full+back+q[-1]*C)+H*B*(sum(q)*n+q[-1]*C+q[-1]*C+sum(a*b for a, b in zip(q, q[1:]))+sum(q)*n+q[-1]*C+sum(q[:-1])+C))/s.unit
        if s.low:
            s.floor.append(sum(s.low)/len(s.low)); s.low = []
        s.bytes += (2 if two else 1)*(G-1)/G*4*(s.numbers-C); s.k += H; old = [q.clone() for q in s.p]; moves = []
        for p, m, v, z, first in got:
            whole = [torch.where(k, a-b, torch.zeros_like(a)) if k is not None else torch.zeros_like(a) for a, b, k in zip(p, old, z)]; moves.append((first, [a-b for a, b in zip(whole, first)]) if two else (whole,))
            for i, k in enumerate(z):
                if k is not None:
                    s.m[i] = torch.where(k, m[i], s.m[i]); s.v[i] = torch.where(k, v[i], s.v[i])
        s.move = [sum(sum(q[i] for q in own) for own in moves) for i in range(len(old))]; alpha = [[c.factor]]*G if c.factor is not None else s.leaders(old, moves)
        s.p = [o+sum(a*q[i] for own, al in zip(moves, alpha) for a, q in zip(al, own)) for i, o in enumerate(old)]

    def leaders(s, old, moves):
        L, n, C = s.L, s.n, s.C; m = min(512, 16*s.cfg.H); rows = s.stream.take(G*m); x, y = s.x[rows], s.t[rows]; plus = lambda a, b: [i+j for i, j in zip(a, b)]; o0 = s.out(old, x); J = []
        for own in moves:
            after = s.out(plus(old, own[0]), x); J.append(after-o0)
            if len(own) == 2:
                J.append(s.out(plus(plus(old, own[0]), own[1]), x)-after)
        K = len(J); P = o0.softmax(1); curve = torch.diag_embed(P)-P[:, :, None]*P[:, None]; s.history.append((torch.stack([torch.stack([torch.einsum('xc,xcd,xd->x', a, curve, b).mean() for b in J]) for a in J]), torch.stack([(a*(y-P)).sum(1).mean() for a in J]), G*m))
        A = b = 0.; w, weights = 1., 0.
        for a_, b_, images in reversed(s.history):              # an old entry fades by the images that came after it
            A, b, weights = A+w*a_, b+w*b_, weights+w; w *= max(0., 1-images/8192)
        A, b = A/weights, b/weights; rho = .05*sum(float(A[i, i]) for i in range(K))/K; free = torch.linalg.inv(A+rho*torch.eye(K, dtype=DOUBLE))@(b+rho/G); alpha = [min(1.25, max(0., float(z))) for z in free]; s.alphas.append(alpha)
        s.u += G*m*((1+K)*(L*n*n+n*C)+K*(K+3)*C)/s.unit; s.bytes += 2*(G-1)/G*4*(K*K+K); k = K//G; return [alpha[g*k:(g+1)*k] for g in range(G)]

    def rename(s):
        """The average of A and b over all renamings of the groups, written out."""
        for t, (A, b, images) in enumerate(s.history):
            k = len(b)//G; turns = [torch.tensor([z*k+e for z in q for e in range(k)]) for q in itertools.permutations(range(G))]; s.history[t] = (sum(A[i][:, i] for i in turns)/24, sum(b[i] for i in turns)/24, images)

    def run(s, labels, charged, moves_seen):
        c = s.cfg; W = c.budget
        if c.arm == 'OR':
            entry = 32
            while s.u < W-1e-12:
                bias = s.u < .02*W; rows = s.stream.take(c.batch); s.k += 1; adam(s.p, s.grad(s.p, rows), s.m, s.v, s.k, rate(c.rate, s.k), s.everything(bias)); s.u += c.batch*s.per/s.unit
                if s.u >= entry-1e-9:
                    entry += 32; s.merged()
            return
        work = s.fresh()
        if c.arm == 'LS':
            outer = [torch.zeros_like(q) for q in s.p] if c.outer else None
            while s.u < W:
                s.local_sgd(work, c.H, c.batch, c.rate, outer); s.merged()
            return
        while s.u < .02*W:
            s.local_sgd(work, 8, 128, 1e-3); s.merged()
        s.m, s.v = ([sum(w[i][j] for w in work)/G for j in range(len(s.p))] for i in (1, 2)); s.bytes += 2*2*(G-1)/G*4*s.numbers
        now = torch.arange(s.L)[:, None].expand(s.L, s.n) if c.arm == 'LY' else None; due = [.02*W, .1*W, .25*W, .5*W]; k = 0
        while s.u < W:
            passed = [a for a in due if s.u >= a]
            if c.arm == 'R2' or (c.arm != 'LY' and passed):
                due = [a for a in due if a not in passed]; new = labels[k]
                if c.arm in ('CP', 'RI'):
                    s.far_moves = max(s.far_moves, far(moves_seen[k], s.move[:-1])); s.u += charged[k][0]; s.bytes += charged[k][1]
                if now is not None:
                    changed = (new != now).sum(1).tolist(); s.bytes += 2*4*(sum(changed)*(s.n+1)+changed[-1]*s.C)/G
                    if sum(changed):
                        s.rename()
                now = new; k += 1
            s.group_round(now); s.merged()


def lists(w: Weights) -> list:
    return [w.W[l].clone() for l in range(w.shape.layers)]+[w.b[l].clone() for l in range(w.shape.layers)]+[w.U.clone(), w.c.clone()]


def far(x: list, y: list) -> float:
    return float(torch.cat([(i-j).flatten() for i, j in zip(x, y)]).norm()/torch.cat([j.flatten() for j in y]).norm())


def check_run(name: str) -> None:
    shape = Shape(width=12); d = data.features(data.made_up((4096, 300, 300), pixels=30, dtype=DOUBLE), 0, 12); setting = Setting(seed=7, report=False, **CASES[name]); t = Trainer(setting, d, shape, sizes={'block': coupling.Size(1024, 256, 1024), 'move': coupling.Size(1024, 512)}); r = Run(t, d, setting)
    labels, charged, seen = [], [], []; true_groups, true_coupled, true_regroup = t.set_groups, t.coupled, t.regroup; back = lambda w: lists(w.permuted(t.unit.argsort(1)))

    def coupled(kind):
        seen.append(back(t.move)[:-1]); return true_coupled(kind)

    def set_groups(new):
        out = true_groups(new); labels.append(torch.empty(4, 12, dtype=torch.int64).scatter_(1, t.unit, t.labels.clone())); return out

    def regroup():
        u, sent = t.meter.u, t.meter.sent['coupling']; true_regroup(); charged.append((t.meter.u-u, t.meter.sent['coupling']-sent))
    t.set_groups, t.coupled, t.regroup = set_groups, coupled, regroup; out = t.run(); r.run(labels, charged, seen); alphas = [e['alpha'] for e in out['events'] if 'alpha' in e]; floor = [e['at_floor'] for e in out['events'] if 'at_floor' in e]; shares = r.floor if setting.factor is None else []
    curve = math.inf if len(out['curve']) != len(r.curve) else max(abs(p['u']-u)+max(abs(i-j) for i, j in zip(p['devA']+p['devB'], a)) for p, (u, a) in zip(out['curve'], r.curve)); wrong = len(alphas) != len(r.alphas) or t.done != r.k
    tell(f'reference {name}', [('weights', far(back(t.w), r.p), 1e-9, 'below'), ('Adam averages', 0. if setting.arm == 'LS' else max(far(back(t.m), r.m), far(back(t.v), r.v)), 1e-9, 'below'), ('averaged weights', max(far(back(w), p) for w, p in zip(t.means, r.means)), 1e-9, 'below'),
                               ('leader factors', max((abs(i-j) for p, q in zip(alphas, r.alphas) for i, j in zip(p, q)), default=0.), 6e-5, 'below'), ('rounds or updates missing', int(wrong), 0, 'below'), ('share of images on the floor', max((abs(i-j) for i, j in zip(floor, shares)), default=0.)+abs(len(floor)-len(shares)), 6e-6, 'below'), ('scorings', curve, 1e-9, 'below'),
                               ('u', abs(out['u']-r.u), 1e-8, 'below'), ('bytes', abs(sum(t.meter.sent.values())-r.bytes), 1e-3, 'below'), ('move given to the coupling', r.far_moves, 1e-9, 'below')]+([('control: images on the floor, share of all', sum(r.floor)/len(r.floor), .01, 'above')] if name == 'floor' else []))
    print(f'   {len(labels)} regroupings, {len(alphas)} rounds, {sum(z not in (0., 1.25) for p in r.alphas for z in p)} of {sum(map(len, r.alphas))} leader factors free'+(f'; images on the floor of the cut step: {sum(r.floor)/len(r.floor):.1%} of all, at most {max(r.floor):.1%} in a round' if r.floor else ''))


# ---- the coupling, one image at a time

def outputs(p, x):
    for l in range(4):
        x = torch.relu(x@p[l].T+p[4+l])
    return x@p[8]+p[9]


def check_coupling() -> None:
    """q, both halves and the values before max(0, .), built again from per-image gradients for the draws that the code itself made."""
    n = 10; N = 4*n; S = Shape(width=n); d = data.features(data.made_up((512, 20, 20), pixels=30, seed=2, dtype=DOUBLE), 2, n); t = Trainer(Setting('OR', 4, 3e-3, 1e9, batch=128), d, S); [t.ordinary() for _ in range(120)]; kept = {'draw': [], 'pairs': []}
    move = Weights(S, torch.randn(S.size, generator=data.rng(5, 'move'), dtype=DOUBLE)*.01); p, m = tuple(lists(t.w)), lists(move); step = torch.cat([torch.cat([m[l], m[4+l][:, None]], 1) for l in range(4)]); draw, pairs = coupling.draw, coupling.pairs_of_different_images; numbers = []
    coupling.draw = lambda *a: kept['draw'].append(draw(*a)) or kept['draw'][-1]; coupling.pairs_of_different_images = lambda *a: kept['pairs'].append(pairs(*a)) or kept['pairs'][-1]; gap = lambda a, b: float((a-b).norm()/b.norm())
    try:
        for kind, size in (('block', coupling.Size(512, 400, 3000)), ('move', coupling.Size(512, 600))):
            kept['draw'].clear(); kept['pairs'].clear(); g = data.rng(3, kind); order = torch.randperm(512, generator=torch.Generator().set_state(g.get_state())); c = coupling.measure(kind, size, t.w, move, d, g, InTurn(Meter(S, G))); raw, halves, seen = [], [], []
            for h in range(2):
                place, error = kept['draw'][h]; image = order[h*256:h*256+256][place]; seen.append(set(image.tolist())); one = torch.func.vmap(torch.func.grad(lambda q, x, e: (outputs(q, x)*e).sum()), (None, 0, 0))(p, d.x[image], error)
                rows = torch.cat([torch.cat([one[l], one[4+l][:, :, None]], 2) for l in range(4)], 1)
                if kind == 'block':
                    s, t_ = kept['pairs'][h]; seen[-1] |= {-1} if bool((image[s] == image[t_]).any()) else set(); K = torch.einsum('kif,kif->ik', rows[s], rows[t_]); size_ = K.norm(dim=1); q = K@K.T/(size_[:, None]*size_).clamp_min(1e-300); raw.append(q); halves.append(q.clamp_min(0))
                else:
                    P = torch.einsum('kif,if->ki', rows, step); P[:, -n:] += torch.einsum('kic,ic->ki', one[8], m[8]); T = P.sum(1); P = P-T[:, None]*(T@P)/(T@T); size_ = P.norm(dim=0); q = (P.T@P)**2/(size_[:, None]**2*size_**2).clamp_min(1e-300); live = (size_ > 0).double(); halves.append(q); raw.append(q-live[:, None]*live/len(P))
            raw, halves = ([x.clone().fill_diagonal_(0) for x in y] for y in (raw, halves)); numbers += [(f'{kind}: before max(0, .)', max(map(gap, c.raw, raw)), 1e-9, 'below'), ('halves', max(map(gap, c.halves, halves)), 1e-9, 'below'), ('mean', gap(c.q, sum(halves)/2), 1e-9, 'below'), ('images in both halves, or an image paired with itself', len(seen[0] & seen[1])+(-1 in seen[0] | seen[1]), 0, 'below')]
    finally:
        coupling.draw, coupling.pairs_of_different_images = draw, pairs
    tell('reference coupling', numbers)


def main(argc: int, *argv: str) -> int:
    if argc < 2:
        print(__doc__); return 2
    for name in ([*CASES, 'coupling'] if argv[1] == 'all' else argv[1:]):
        begin = time.perf_counter(); check_coupling() if name == 'coupling' else check_run(name); print(f'   {time.perf_counter()-begin:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
