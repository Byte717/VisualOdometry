"""Stage 0 of X11 (SPEC section 8): code checks 1 to 7 on tiny 64-bit nets (check 5: also the real width) with made-up images. They say whether the code is right, nothing about the idea.
usage: python checks.py all | 1 2 ... 7 heads books swap alike broken
       python checks.py time random|real [budget in u] [arm[:version[:H[:batch]]] ...]      check 8: five ordinary full runs (or the arms named), prints seconds only
       python checks.py learn | parts                                               made-up images: does every arm train at all? | milliseconds per part of a round
Every check prints one line with its numbers and limits. A failed check ends the program with an error."""
import copy
import gzip
import hashlib
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from scipy.stats import spearmanr
from torch.nn.functional import cross_entropy, relu
from torch.utils.flop_counter import FlopCounterMode

import cost
import coupling
import data
import engine
import grouping
import leaders
import local
from cost import Meter
from engine import GPUS, Setting, Trainer
from net import Shape, Weights, everything, forward, start_weights
from team import InTurn, Processes

DOUBLE = torch.float64
TINY = Shape(width=16)
FAR, DOWN = 3., 1.              # moves, in spreads of the weights, after which the loss of many images lies on the floor of the cut step: in any direction, and down the slope


def tell(name: str, numbers: list) -> None:
    """numbers: (what, value, limit, 'below' or 'above'). Prints one line; fails loudly."""
    good = all(v <= limit if way == 'below' else v >= limit for _, v, limit, way in numbers)
    print(f'check {name}: {"PASS" if good else "FAIL"} | '+' | '.join(f'{what} {v:.3g} ({"limit" if way == "below" else "at least"} {limit:g})' for what, v, limit, way in numbers), flush=True)
    if not good:
        raise SystemExit(f'check {name} FAILED')


def apart(x, y) -> float:
    """Relative error of x against y, both a tensor or a list of tensors."""
    x, y = (torch.cat([k.flatten() for k in z]) if isinstance(z, (list, tuple)) else z.flatten() for z in (x, y)); return float((x-y).norm()/y.norm())


def tiny_data(shape: Shape = TINY, sizes=(4096, 200, 200), seed: int = 0) -> data.Data:
    return data.features(data.made_up(sizes, pixels=30, seed=seed, dtype=DOUBLE), seed, shape.width)


def trained(d: data.Data, shape: Shape = TINY, steps: int = 150) -> Trainer:
    """A tiny net after some ordinary steps, so that signals and outputs are not those of a random net."""
    t = Trainer(Setting('OR', 1, 3e-3, 1e9, batch=128), d, shape)
    for _ in range(steps):
        t.ordinary()
    return t


# ---- the same network written a second time, for autograd

def reference(flat: torch.Tensor, shape: Shape, x: torch.Tensor) -> torch.Tensor:
    w = Weights(shape, flat)
    for l in range(shape.layers):
        x = relu(x@w.W[l].T+w.b[l])
    return x@w.U+w.c


def reference_gradient(w: Weights, x: torch.Tensor, t: torch.Tensor) -> Weights:
    flat = w.flat.clone().requires_grad_(); cross_entropy(reference(flat, w.shape, x), t).backward(); return Weights(w.shape, flat.grad)


def one_round(arm: str, H: int, rounds: int, d: data.Data) -> float:
    """Rounds with H exact steps, the same images on every GPU, changes added with factor 1, new groups every second round, against autograd with torch.optim.Adam."""
    t = Trainer(Setting(arm, 3, 1e-3, 400, H=H, version='V1', same_images=True, report=False), d, TINY); t.start(); images = copy.deepcopy(t.stream); images.draw = copy_of(t.stream.draw); begin = t.w.flat.clone()
    flat = begin.clone().requires_grad_(); adam = torch.optim.Adam([flat]); adam.state[flat] = {'step': torch.tensor(float(t.done)), 'exp_avg': t.m.flat.clone(), 'exp_avg_sq': t.v.flat.clone()}
    for k in range(rounds):
        if arm == 'LY':
            t.layer_groups()
        elif k % 2 == 0:
            t.regroup()
        t.local_phase(); t.merge(torch.ones(GPUS, 1, dtype=DOUBLE)); order = images.take(GPUS, H*engine.BATCH)[0].view(H, -1)
        for h in range(H):
            adam.zero_grad(); cross_entropy(reference(flat, TINY, d.x[order[h]]), d.t[order[h]]).backward(); step = int(adam.state[flat]['step'])+1; adam.param_groups[0]['lr'] = 1e-3*min(1, step/100); adam.step()
            flat.data[-TINY.outputs:] = begin[-TINY.outputs:]           # the output biases train in the start phase only
    return apart(t.w.permuted(t.unit.argsort(1)).flat-begin, flat.detach()-begin)


def check_1() -> None:
    d = tiny_data(); numbers = [(f'{arm} change of the weights against ordinary Adam, 5 rounds of H = 1, new groups in between', one_round(arm, 1, 5, d), 1e-5, 'below') for arm in ('CP', 'R1', 'LY')]
    tell('1', numbers+[('control: the same with H = 4 must differ', one_round('R1', 4, 2, d), 1e-3, 'above')])


def check_2() -> None:
    """At the start of a round the cut gradient is the full gradient; away from it, it is the gradient of the loss written in 5.4 with the floor of Amendment 1, also so far away that many images lie on the floor."""
    d = tiny_data(); worst = {'at the start': 0., 'output weights at the start': 0., 'layer groups at the start': 0., 'after moving': 0., 'after moving far': 0.}; stopped, miscounted = [], 0.; t = trained(d); L = TINY.layers
    labels = grouping.random_labels(L, TINY.width, GPUS, data.rng(5, 'check')); t.set_groups(labels); w = t.w; pool = torch.arange(300); every = torch.arange(300)[None]
    full = reference_gradient(w, d.x[pool], d.t[pool])
    for span in t.spans:
        cut = local.Cut(w, d, pool, every, span); got = cut(0); want = full.rows(span)
        worst['at the start'] = max([worst['at the start']]+[apart(a, b) for a, b in zip(got, want)]); worst['output weights at the start'] = max(worst['output weights at the start'], apart(got[-1], want[-1]))
        g = data.rng(7, 'nudge')
        for how, size in (('after moving', .05), ('after moving far', FAR)):
            moved = w.copy(); [r.add_(size*r.std()*torch.randn(r.shape, generator=g, dtype=DOUBLE)) for r in moved.rows(span)]
            cut.w, cut.at_floor = moved, 0; got = cut(0); want, low = written_loss_gradient(w, moved, span, d.x[pool], d.t[pool]); worst[how] = max(worst[how], apart(got, want)); miscounted += abs(int(cut.at_floor)-low)
        stopped.append(low/len(pool))
    for l in range(L):
        span = [(0, TINY.width) if k == l else (0, 0) for k in range(L)]; worst['layer groups at the start'] = max(worst['layer groups at the start'], apart(local.cut_layer(w, d, pool, every, span)(0), full.rows(span)))
    tell('2', [(f'cut gradient, largest relative error {k}', v, 1e-5, 'below') for k, v in worst.items()]+[('images on the floor, counted wrongly', miscounted, 0, 'below'), ('control: share of images on the floor after moving far, least of the groups', min(stopped), .02, 'above'), ('most', max(stopped), .98, 'below')])


def of_each_image(o: torch.Tensor, t: torch.Tensor, shape: Shape) -> torch.Tensor:
    """Cross-entropy of every image, the classifiers side by side added."""
    return sum(cross_entropy(o[:, h:h+shape.classes], t[:, h:h+shape.classes], reduction='none') for h in range(0, shape.outputs, shape.classes))


def written_loss_gradient(old: Weights, new: Weights, span: list, x: torch.Tensor, t: torch.Tensor) -> tuple[list, int]:
    """Autograd of the mean over the images of max(0, cross-entropy(o0 + V_g a_g - V0_g a0_g) + sum_l <r_l, a_g,l - a0_g,l>), with r_l from autograd too; and the number of images below 0."""
    L, n = old.shape.layers, old.shape.width; a0, o0 = forward(old, x); inputs = [torch.zeros(len(x), n, dtype=DOUBLE, requires_grad=True) for _ in range(L)]; a = x
    for l in range(L):
        a = relu(a@old.W[l].T+old.b[l]+inputs[l])
    d = torch.autograd.grad(of_each_image(a@old.U+old.c, t, old.shape).sum(), inputs); rows = [r.clone().requires_grad_() for r in new.rows(span)]; own, extra = None, 0.
    for l, (s, e) in enumerate(span):
        z = a0[l].clone()
        if l:
            i, j = span[l-1]; z = torch.cat([z[:, :i], own, z[:, j:]], 1)
        own = relu(z@rows[2*l].T+rows[2*l+1])
        if l < L-1:
            i, j = span[l+1]; others = [k for k in range(n) if not i <= k < j]; r = d[l+1][:, others]@old.W[l+1][others, s:e]; extra = extra+(r*(own-a0[l+1][:, s:e])).sum(1)
    s, e = span[-1]; loss = of_each_image(o0+own@rows[-1]-a0[-1][:, s:e]@old.U[s:e], t, old.shape)+extra; return list(torch.autograd.grad(loss.clamp_min(0).mean(), rows)), int((loss < 0).sum())


def check_3() -> None:
    d = tiny_data(); t = trained(d); t.set_groups(grouping.random_labels(4, TINY.width, GPUS, data.rng(5, 'check'))); w = t.w; x, y = d.x[:400], d.t[:400]; numbers = []
    down = reference_gradient(w, d.x[400:800], d.t[400:800]); g = data.rng(6, 'check'); noise = torch.randn(TINY.size, generator=g, dtype=DOUBLE); noise[-TINY.outputs:] = 0; down.flat[-TINY.outputs:] = 0
    direction = -down.flat/down.flat.norm()+noise/noise.norm(); size = 1e-5*w.flat.norm()/direction.norm()
    early, move = Weights(TINY, size*direction*.4), Weights(TINY, size*direction*.4+size*noise/noise.norm()*.7)
    for moved in ([move], [early, move]):
        A, b = leaders.statistics(w, [Weights(TINY, w.flat+z.flat) for z in moved], t.spans, x, y); o = reference(w.flat, TINY, x); p = o.softmax(1); J = []
        for span in t.spans:
            for part in ([move] if len(moved) == 1 else [early, Weights(TINY, move.flat-early.flat)]):
                v = w.zeros(); [r.copy_(k) for r, k in zip(v.rows(span), part.rows(span))]; J.append(torch.func.jvp(lambda f: reference(f, TINY, x), (w.flat,), (v.flat,))[1])
        C = torch.diag_embed(p)-p[:, :, None]*p[:, None]; J = torch.stack(J); numbers += [(f'A, {len(moved)} directions per group', apart(A, torch.einsum('vxc,xcd,wxd->vw', J, C, J)), 1e-3, 'below'), ('b', apart(b, torch.einsum('vxc,xc->v', J, y-p)), 1e-3, 'below')]
    alpha = torch.rand(8, generator=g, dtype=DOUBLE)*1.25; A, b = A/len(x), b/len(x); drop = lambda s: float(cross_entropy(o+s*torch.einsum('v,vxc->xc', alpha, J), y)-cross_entropy(o, y))
    a = alpha.view(4, 2)[t.labels]; step = Weights(TINY, w.flat.clone()); t.move, t.early, t.two, t.w = move, early, True, step; t.merge(alpha.view(4, 2)); real = float(cross_entropy(reference(t.w.flat, TINY, x), y)-cross_entropy(o, y))
    told = float(-alpha@b+alpha@A@alpha/2); curve = float(alpha@A@alpha); big = 300
    numbers += [('loss change of a small merged step against the model', abs(real/told-1), 1e-2, 'below'), ('its curvature against the loss along the outputs', abs((drop(big)+drop(-big))/(big**2*curve)-1), 1e-2, 'below')]
    P = leaders.Pool(4, 2); P.add(A, b, 2048); P.add(2*A, b, 2048); blend = (.75*A+2*A)/1.75; numbers.append(('pooling over rounds', apart(P.A/P.weight, blend), 1e-12, 'below'))
    from itertools import permutations
    turns = [torch.tensor([2*i+k for i in q for k in (0, 1)]) for q in permutations(range(4))]; mean = sum(P.A[q][:, q] for q in turns)/24; level = sum(P.b[q] for q in turns)/24; P.forget_names()
    numbers.append(('average over all renamings', apart(P.A, mean)+apart(P.b, level), 1e-12, 'below'))
    R = torch.randn(8, 8, generator=data.rng(12, 'solve'), dtype=DOUBLE); S = R@R.T+torch.eye(8, dtype=DOUBLE); r = S@torch.linspace(-.6, 3., 8, dtype=DOUBLE); Q = leaders.Pool(4, 2); Q.add(S, r, 2048); Q.add(2*S, r, 2048)       # made so that some factors are free and some sit on a limit
    T = 2.75*S/1.75; rho = .05*T.diagonal().mean(); free = torch.linalg.inv(T+rho*torch.eye(8, dtype=DOUBLE))@(r+rho/4); inside = int(((free > 0) & (free < 1.25)).sum()); got = Q.solve()
    tell('3', numbers+[('leader factors against the formula of 5.6', apart(got.flatten(), free.clamp(0, 1.25)), 1e-10, 'below'), ('of 8, free', inside, 3, 'above'), ('on a limit', 8-inside, 2, 'above'), ('their share', abs(leaders.clipped(got)-(8-inside)/8), 0, 'below')])


def ranks(q: torch.Tensor, truth: torch.Tensor, live: torch.Tensor) -> float:
    use = live[:, None] & live[None]; use = torch.triu(use, 1); return float(spearmanr(q[use].numpy(), truth[use].numpy())[0])


def check_4() -> None:
    """Exact coupling against explicit blocks by autograd (a very small net), then the drawn coupling against the exact one on the same images (64 units)."""
    numbers = []; small = Shape(width=6); d = tiny_data(small, (4096, 10, 10)); w = trained(d, small, 60).w; x = d.x[:24]; units = torch.arange(24); n = small.width
    J = torch.func.jacrev(lambda f: reference(f, small, x))(w.flat); p = reference(w.flat, small, x).softmax(1); C = torch.diag_embed(p)-p[:, :, None]*p[:, None]
    index = Weights(small, torch.arange(small.size)); rows = [torch.cat([index.W[l, i], index.b[l, i:i+1]]) for l in range(4) for i in range(n)]
    F = [[torch.einsum('xca,xcd,xdb->xab', J[:, :, a], C, J[:, :, b]) for b in rows] for a in rows]; far = lambda f: float((f.sum(0)**2).sum()-(f**2).sum()); T = torch.tensor([[far(f) for f in r] for r in F], dtype=DOUBLE)
    size = T.diagonal().clamp_min(0).sqrt(); T = T/(size[:, None]*size).clamp_min(1e-300); numbers.append(('exact blocks against explicit ones', apart(coupling.exact_block(w, x, units), T), 1e-8, 'below'))
    move = Weights(small, torch.randn(small.size, generator=data.rng(8, 'check'), dtype=DOUBLE)); outs = [torch.cat([index.U[i]]) for i in range(n)]; own = [torch.cat([r, outs[k-3*n]]) if k >= 3*n else r for k, r in enumerate(rows)]
    along = torch.stack([J[:, :, a]@move.flat[a] for a in own]); M = torch.einsum('ixc,xcd,jxd->ij', along, C, along); shared = M.sum(0); M = M-shared[:, None]*shared/M.sum(); size = M.diagonal()
    numbers.append(('exact move terms against explicit ones', apart(coupling.exact_move(w, move, x, units), M*M/(size[:, None]*size).clamp_min(1e-300)), 1e-8, 'below'))

    d = tiny_data(TINY, (1024, 10, 10)); t = trained(d, steps=300); move = Weights(TINY, torch.randn(TINY.size, generator=data.rng(9, 'check'), dtype=DOUBLE)); units = torch.arange(64)
    for kind, size, limit in (('block', coupling.Size(1024, 2*8000, 2*400000), .055), ('move', coupling.Size(1024, 2*200000), .03)):
        g = data.rng(4, kind); pool = torch.randperm(1024, generator=copy_of(g)); c = coupling.measure(kind, size, t.w, move, d, g, InTurn(Meter(TINY, GPUS))); worst, far = 1., 0.
        for q, half in zip(c.raw, (pool[:512], pool[512:])):
            truth = coupling.exact_block(t.w, d.x[half], units) if kind == 'block' else coupling.exact_move(t.w, move, d.x[half], units); live = truth.diagonal() > .5; worst = min(worst, ranks(q, truth, live)); off = ~torch.eye(64, dtype=torch.bool); far = max(far, apart((q*off)[live], (truth*off)[live]))
        numbers += [(f'{kind}: rank correlation of drawn and exact, worse half, {int(live.sum())} live units', worst, .9, 'above'), ('relative error', far, limit, 'below')]
    tell('4', numbers)


def copy_of(g: torch.Generator) -> torch.Generator:
    return torch.Generator().set_state(g.get_state())


def check_5() -> None:
    """The cost formulas against the table of section 4 (real width), then the counter against the products really done (counted by torch) at the real width."""
    S = Shape(); n = S.width; unit = 512*cost.step(S, everything(S)); P = S.size; quarter = [(0, n//4)]*4; near = lambda what, got, want, tol=.01: (f'{what} {got:.4g} against {want:.4g}, off by', abs(got/want-1), tol, 'below')
    layer = [[(0, n) if l == g else (0, 0) for l in range(4)] for g in range(4)]
    numbers = [near('u in billions', unit/1e9, 2.75*512*P/1e9), near('exact step', 512*cost.step(S, quarter)/unit, (1+3/4+1/4)/2.75), near('cut step', 512*cost.cut_step(S, quarter)/unit, (1/4+3/64+1/4)/2.75),
               near('pool pass', 512*cost.pool_pass(S, quarter)/unit, 1.75/2.75), near('leader step', 512*cost.leader(S, 4)/unit, 5/2.75), near('with two directions', 512*cost.leader(S, 8)/unit, 9/2.75)]
    numbers += [near(f'layer group {g+1}', 512*cost.step(S, s, first=g)/unit, ((4-g)/4+(3-g)/4+1/4)/2.75) for g, s in enumerate(layer)]
    m = Meter(S, GPUS); team = InTurn(m); w = Weights(S, torch.zeros(P)); spans = [[(g*n//4, (g+1)*n//4)]*4 for g in range(4)]; team.share('moves', w, spans); team.total('weights', {0: w.flat})
    old = torch.zeros(4, n, dtype=torch.int64); new = old.clone(); new[0, 0] = 1; team.move_units('one unit', [w, w], old, new)
    numbers += [near('groups, MB per round', m.sent['moves']/1e6, 29.6), near('local SGD, MB per round', m.sent['weights']/1e6, 59.1), near("one unit's Adam averages, KB", m.sent['one unit']*GPUS/1e3, 12.6)]
    tell('5a', numbers)

    d = data.features(data.made_up((9000, 10, 10)), 0, n); numbers = []; units = {}
    for name, version, arm, two in (('exact round', 'V1', 'R1', 1), ('cut round', 'V2', 'R1', 1), ('cut round, two directions', 'V3', 'R1', 2), ('layer groups, exact', 'V1', 'LY', 1), ('layer groups, cut', 'V2', 'LY', 1)):
        t = Trainer(Setting(arm, 1, 1e-3, 1e6, H=4, version=version), d); t.layer_groups() if arm == 'LY' else t.regroup(); before = t.meter.u; done = products_done(lambda: t.merge(t.local_phase() or t.lead())); numbers.append(near(name+', u', t.meter.u-before, done/unit))
    t = Trainer(Setting('LS', 1, 1e-3, 1e6, H=2, batch=128), d); done = products_done(lambda: t.local_sgd(t.workers(), 2, 128, 1e-3)); numbers.append(near('local SGD round, u', t.meter.u, done/unit))
    for kind, about in (('block', 19), ('move', 16)):
        t = Trainer(Setting('CP', 1, 1e-3, 1e6, version='V2' if kind == 'block' else 'V3', report=False), d); t.move = start_weights(S, 5); done = products_done(t.regroup); units[kind] = t.meter.u; numbers.append(near(f'{kind} coupling and grouping, u', t.meter.u, done/unit)); numbers.append(near('the same', t.meter.u, about, .1))
    tell('5b', numbers); H = 32; a, b, c, e = (512*k/unit for k in (cost.step(S, quarter), cost.cut_step(S, quarter), cost.pool_pass(S, quarter)/4, cost.leader(S, 4)))
    print(f'   for information: all GPUs per update at H = 32: exact groups {4*(a+e/H):.2f} u, cut groups {4*(b+c+e/H):.2f} u; coupling after the repair step: see notes')


def products_done(act) -> float:
    """Multiply-adds of all matrix products inside act, as torch counts them."""
    with FlopCounterMode(display=False) as f:
        act()
    return f.get_total_flops()/2


def check_6() -> None:
    """Random numbers in place of the signals: groups found on one half must show nothing on the other. And values whose total is not above zero must never count as agreeing halves."""
    S = Shape(width=64); d = tiny_data(S); w = trained(d, S, 100).w; move = start_weights(S, 9, dtype=DOUBLE); numbers = []
    for kind, size in (('block', coupling.Size(4096, 1024, 8192)), ('move', coupling.Size(4096, 1024))):
        c = coupling.measure(kind, size, w, move, d, data.rng(1, kind), InTurn(Meter(S, GPUS)), noise=data.rng(2, 'noise')); own = other = 0.; far = []
        for i in (0, 1):
            label = grouping.coupled_labels(c.halves[i], 4, GPUS, data.rng(3, kind))[0]; chance = torch.stack([grouping.random_labels(4, 64, GPUS, data.rng(k, 'chance')) for k in range(200)])
            here, there, usual = (grouping.inside(q, z, GPUS)*GPUS-1 for q, z in ((c.halves[i], label), (c.halves[1-i], label), (c.halves[1-i], chance))); own += float(here)/2; other += float(there)/2; far.append(abs(float((there-usual.mean())/usual.std())))
        numbers += [(f'{kind}: extra share on the own half', own, .02, 'above'), ('on the other half, size', abs(other), .1*own, 'below'), ('distance from 200 random splits, in spreads', max(far), 4, 'below')]
    g = data.rng(4, 'nothing'); x = torch.randn(256, 256, generator=g, dtype=DOUBLE); x = (x+x.T).fill_diagonal_(0); x = (x-x.sum()/(256*255)-1e-3).fill_diagonal_(0); none = coupling.Coupling(x.clamp_min(0), [x.clamp_min(0)]*2, [x]*2)
    empty = grouping.agreement(none, 4, GPUS, g); tell('6', numbers+[('halves whose total is below zero, taken as agreeing', empty['agree'], 0, 'below'), ('or given a share', int(empty['other_beyond_strength'] == empty['other_beyond_strength']), 0, 'below')])


PARALLEL = [('CP', 'V1'), ('CP', 'V2'), ('CP', 'V3'), ('R2', 'V2'), ('LY', 'V1'), ('LY', 'V3'), ('CP0', 'V3'), ('LS', 'outer'), ('DP', '')]
SMALL_SIZES = {'block': coupling.Size(512, 256, 1024), 'move': coupling.Size(512, 512)}


def parallel_run(arm: str, version: str, team=None) -> Trainer:
    s = Setting(arm, 2, 1e-2, 500, H=16, batch=128 if arm == 'LS' else 512, outer=version == 'outer', version=version if version.startswith('V') else 'V2', factor=.5 if arm == 'CP0' else None)
    t = Trainer(s, tiny_data(sizes=(2048, 100, 100)), TINY, team, sizes=SMALL_SIZES); t.result = t.run(); return t


def process(rank: int, folder: str) -> None:
    torch.set_num_threads(1); dist.init_process_group('gloo', init_method=f'file://{folder}/meet', rank=rank, world_size=GPUS); out = {}
    for arm, version in PARALLEL:
        t = parallel_run(arm, version, Processes(Meter(TINY, GPUS))); out[arm+version] = (t.w.flat, t.result['u'], dict(t.meter.sent), t.means[1].flat)
    torch.save(out, f'{folder}/{rank}.pt'); dist.destroy_process_group()


def check_7() -> None:
    with tempfile.TemporaryDirectory() as folder:
        torch.multiprocessing.spawn(process, (folder,), nprocs=GPUS); got = [torch.load(f'{folder}/{r}.pt') for r in range(GPUS)]
    numbers = []
    for arm, version in PARALLEL:
        t = parallel_run(arm, version); k = arm+version; same = all(g[k][1] == t.result['u'] and g[k][2] == dict(t.meter.sent) for g in got)
        numbers.append((f'{arm} {version} weights', max(max(apart(g[k][0], t.w.flat), apart(g[k][3], t.means[1].flat)) for g in got)+(0 if same else 1), 1e-5, 'below'))
    tell('7', numbers)


def check_heads() -> None:
    """Not in the SPEC's list: the parts that only the planted net of Stage 1a needs, four classifiers side by side and links held at zero."""
    p = torch.softmax(torch.randn(5, 6, generator=data.rng(1, 'heads'), dtype=DOUBLE).view(5, 2, 3)*1.5, -1).flatten(1); draws = 400000; x, error = coupling.draw(p, 2, draws, data.rng(2, 'heads')); q = p.view(5, 2, 3)
    label = error.view(-1, 2, 3).argmin(-1); seen = torch.bincount(x*9+label[:, 0]*3+label[:, 1], minlength=45).double()/draws; every = torch.eye(3, dtype=DOUBLE); far = ((every[None, None]-q[:, :, None])**2).sum(-1)
    want = (q[:, 0, :, None]*q[:, 1, None]*(far[:, 0, :, None]+far[:, 1, None])).flatten(); want = want/want.sum(); numbers = [('two heads: chances of the drawn labels, largest gap in spreads', float(((seen-want)/(want/draws).sqrt()).abs().max()), 5, 'below')]
    S = Shape(width=32, heads=4); net = torch.stack([torch.randperm(32, generator=data.rng(l, 'nets')) % 4 for l in range(5)]); net[0] = torch.arange(32)//8; images = data.made_up((4096, 200, 200), pixels=30, dtype=DOUBLE)
    d = data.features(images, 1, 8); turn = [torch.randperm(4096, generator=data.rng(h, 'turn')) for h in range(4)]; d = data.Data(torch.cat([d.x[t] for t in turn], 1), torch.cat([d.t[t] for t in turn], 1), (4096, 0, 0))
    mask = Weights(S, torch.ones(S.size, dtype=DOUBLE)); [mask.W[l].copy_(net[l+1][:, None] == net[l][None]) for l in range(4)]; mask.U.copy_((net[4][:, None] == torch.arange(4)[None]).repeat_interleave(10, 1))
    t = Trainer(Setting('OR', 1, 3e-3, 1e9, batch=128), d, S, mask=mask); [t.ordinary() for _ in range(150)]; y = d.t[:200].view(200, 4, 10).argmax(-1); flat = t.w.flat.clone().requires_grad_()
    sum(cross_entropy(reference(flat, S, d.x[:200]).view(200, 4, 10)[:, h], y[:, h]) for h in range(4)).backward(); full = Weights(S, flat.grad)
    fresh = start_weights(Shape(width=256, heads=4), 1, dtype=DOUBLE, mask=wide_mask()); spread = lambda part: float((part[part != 0]**2).mean()*64/2)
    numbers += [('start weights against variance 2 / existing inputs, off by', max(abs(spread(fresh.W)-1), abs(spread(fresh.U)-1)), .1, 'below'), ('links held at zero', float((t.w.flat*(1-mask.flat)).abs().max()), 0, 'below'), ('gradient against autograd', apart(local.gradients(t.w, d.x[:200], d.t[:200], everything(S)), full.rows(everything(S))), 1e-10, 'below')]
    t.set_groups(grouping.random_labels(4, 32, GPUS, data.rng(5, 'check'))); full = reference_heads(t.w, d); numbers.append(('cut gradient at the start', max(apart(local.Cut(t.w, d, torch.arange(200), torch.arange(200)[None], s)(0), full.rows(s)) for s in t.spans), 1e-10, 'below')); far, low = 0., []
    for s in t.spans:                                                   # the floor is for the image: all its cross-entropies together
        cut = local.Cut(t.w, d, torch.arange(200), torch.arange(200)[None], s); moved = t.w.copy(); [r.sub_(DOWN*r.std()/k.std()*k) for r, k in zip(moved.rows(s), cut(0))]; cut.w = moved; want, k = written_loss_gradient(t.w, moved, s, d.x[:200], d.t[:200]); far = max(far, apart(cut(0), want)); low.append(k/200)
    numbers += [('cut gradient after moving far', far, 1e-10, 'below'), ('control: share of images on the floor, group with most', max(low), .05, 'above')]
    move = Weights(S, 1e-6*t.w.flat*torch.randn(S.size, generator=data.rng(3, 'move'), dtype=DOUBLE)); A, b = leaders.statistics(t.w, [Weights(S, t.w.flat+move.flat)], t.spans, d.x[:200], d.t[:200]); J = []
    for s in t.spans:
        v = t.w.zeros(); [r.copy_(k) for r, k in zip(v.rows(s), move.rows(s))]; J.append(torch.func.jvp(lambda f: reference(f, S, d.x[:200]), (t.w.flat,), (v.flat,))[1].view(200, 4, 10))
    J = torch.stack(J); p = reference(t.w.flat, S, d.x[:200]).view(200, 4, 10).softmax(-1); C = torch.diag_embed(p)-p[..., None]*p[..., None, :]; numbers.append(('leader matrix', apart(A, torch.einsum('vxhc,xhcd,wxhd->vw', J, C, J)), 1e-3, 'below'))
    home = torch.stack([net[l+1][t.unit[l]] for l in range(4)]); g = data.rng(9, 'planted')
    for kind, size in (('block', coupling.Size(4096, 1024, 8192)), ('move', coupling.Size(4096, 4096))):
        t.move = Weights(S, start_weights(S, 5, dtype=DOUBLE).flat*Weights(S, mask.flat).permuted(t.unit).flat); c = coupling.measure(kind, size, t.w, t.move, d, g, InTurn(Meter(S, GPUS))); lab = grouping.coupled_labels(c.q, 4, GPUS, data.rng(1, 'planted'))[0]
        live = c.q.sum(1).view(4, 32) > 0; common = torch.bincount((lab*4+home)[live], minlength=16).view(4, 4); numbers.append((f'{kind}: live units with their own net, {int(live.sum())} of 128 live', float(common.amax(1).sum()/live.sum()), .95, 'above'))
    tell('extra, several classifiers', numbers)


def wide_mask() -> Weights:
    S = Shape(width=256, heads=4); mask = Weights(S, torch.zeros(S.size, dtype=DOUBLE)); net = torch.arange(256) % 4; mask.W.copy_(net[:, None] == net); mask.U.copy_((net[:, None] == torch.arange(4)).repeat_interleave(10, 1)); return mask


def reference_heads(w: Weights, d: data.Data) -> Weights:
    flat = w.flat.clone().requires_grad_(); o = reference(flat, w.shape, d.x[:200]).view(200*w.shape.heads, -1); (cross_entropy(o, d.t[:200].view(o.shape), reduction='sum')/200).backward(); return Weights(w.shape, flat.grad)


def check_books() -> None:
    """Not in the SPEC's list: the loader on made-up files of the same form, the split, the image order, the averaged weights and the work to target."""
    g = np.random.default_rng(0); labels = g.permutation(np.repeat(np.arange(10), 6000)).astype(np.uint8); pixels = g.integers(0, 256, (60000, 28, 28), dtype=np.uint8); wrong = 0
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder); sums = {}
        for name, x in (('train-images-idx3-ubyte.gz', pixels), ('train-labels-idx1-ubyte.gz', labels), ('t10k-labels-idx1-ubyte.gz', labels[:10])):
            raw = gzip.compress(bytes([0, 0, 8, x.ndim])+np.array(x.shape, '>i4').tobytes()+x.tobytes(), 1); (folder/name).write_bytes(raw); sums[name] = hashlib.md5(raw).hexdigest()
        wrong += not np.array_equal(data.read('train-images-idx3-ubyte.gz', folder, sums), pixels); wrong += not np.array_equal(data.read('train-labels-idx1-ubyte.gz', folder, sums), labels)
        for error, act in ((PermissionError, lambda: data.read('t10k-labels-idx1-ubyte.gz', folder, sums)), (PermissionError, lambda: data.read('t10k-images-idx3-ubyte.gz')), (ValueError, lambda: data.read('train-labels-idx1-ubyte.gz', folder))):
            try:
                act(); wrong += 1
            except error:
                pass
        parts = data.saved_split(labels, folder/'split.npz'); again = data.saved_split(labels, folder/'split.npz')
    wrong += [len(p) for p in parts] != [50000, 5000, 5000]; wrong += len(np.unique(np.concatenate(parts))) != 60000; wrong += any(np.bincount(labels[p]).tolist() != [len(p)//10]*10 for p in parts); wrong += not all(map(np.array_equal, parts, again))
    a, b = data.Stream(3, 1000), data.Stream(3, 1000); order = torch.cat([a.take(4, 100).flatten() for _ in range(10)]); wrong += not torch.equal(order, torch.cat([b.take(1, 250)[0] for _ in range(16)])); wrong += any(len(k.unique()) != 1000 for k in order.split(1000))
    curve = [{'u': u, 'devA': [y]} for u, y in ((10, .5), (20, .9), (30, .7), (40, .8), (50, .9), (60, .6))]; reach = lambda target, budget=100: engine.work_to_target(curve, 'devA', 0, target, budget)
    wrong += abs(reach(.75)-35) > 1e-9; wrong += reach(.5) != 10; wrong += reach(.95) is not None; wrong += reach(.75, 34) is not None; wrong += reach(.85) is not None        # one scoring above the target is not enough
    t = Trainer(Setting('OR', 1, 1e-3, 400), tiny_data(), TINY); seen = []; entry = t.after_merge; t.after_merge = lambda: (seen.append((t.meter.u, t.w.flat.clone())), entry()); t.run(); far = 0.
    for tau, mean in zip(t.s.averages, t.means):
        old = [np.exp(-(seen[-1][0]-u)/tau) for u, _ in seen]; share = np.diff([0.]+old); far = max(far, apart(mean.flat, sum(s*w for s, (_, w) in zip(share, seen))))
    wrong += [round(u) for u, _ in seen] != list(range(32, 401, 32)); tell('extra, loader and books', [('wrong answers', wrong, 0, 'below'), ('averaged weights against the written-out sum', far, 1e-10, 'below')])


def swap_by_hand(q: torch.Tensor, labels: torch.Tensor, groups: int) -> tuple[torch.Tensor, int]:
    """The swaps of 5.3 as NOTES_build.md describes them (reading 12), every gain by adding up the whole coupling inside the groups again."""
    L, n = labels.shape; K = min(n//groups, grouping.CANDIDATES); z = labels.flatten().clone(); inside = lambda z: float(q[z[:, None] == z].sum())/2; whole = abs(float(q.sum()))
    for sweep in range(1, 11):
        grown = 0.
        for a in range(groups):
            for b in range(a+1, groups):
                pull = q[:, z == b].sum(1)-q[:, z == a].sum(1); pairs = []
                for l in range(L):
                    own = [i for i in range(l*n, l*n+n)]; go = sorted((i for i in own if z[i] == a), key=lambda i: -pull[i])[:K]; come = sorted((i for i in own if z[i] == b), key=lambda i: pull[i])[:K]; pairs += [(float(pull[i]-pull[j]), i, j) for i, j in zip(go, come)]
                now, new, best, kept = inside(z), z.clone(), 0., z
                for _, i, j in sorted(pairs, reverse=True):
                    new[i], new[j] = b, a; gain = inside(new)-now
                    if gain > best:
                        best, kept = gain, new.clone()
                grown += best
                if best > 1e-6*whole:
                    z = kept
        if grown <= 1e-4*whole:
            break
    return z.view(L, n), sweep


def check_swap() -> None:
    """Not in the SPEC's list: the swaps against the same rule by brute force, for coupling groups and for the worst case; and no single swap may be left that gains much."""
    other, left, L, n = 0, 0., 4, 24; first = torch.arange(L*n)//n
    for seed in range(6):
        g = data.rng(seed, 'swap'); home = grouping.random_labels(L, n, GPUS, g).flatten(); size = torch.rand(L*n, generator=g, dtype=DOUBLE)+.5; q = torch.where(home[:, None] == home, .12, .07)*size[:, None]*size+torch.randn(L*n, L*n, generator=g, dtype=DOUBLE)*.04; q = ((q+q.T)/2).clamp_min(0).fill_diagonal_(0)
        for sign in (1, -1):
            begin = grouping.random_labels(L, n, GPUS, g); z, sweeps = grouping.swap(sign*q, begin, GPUS); hand, turns = swap_by_hand(sign*q, begin, GPUS); other += int((z != hand).sum())+abs(sweeps-turns)
            z = z.flatten(); near = sign*q@torch.nn.functional.one_hot(z, GPUS).to(q); own = near.gather(1, z[:, None]); gain = near[:, z]-own; gain = gain+gain.T-2*sign*q; gain[(first[:, None] != first) | (z[:, None] == z)] = 0; left = max(left, 2*float(gain.max())/float(q.sum()))
    seen, true, back = [], torch.linalg.eigh, 0                         # both ways to the eigenvectors must solve in 64 bits and hand back what they were given
    torch.linalg.eigh = lambda m: seen.append(m.dtype) or true(m)
    try:
        for N in (96, grouping.DENSE+76):
            q = torch.rand(N, N, generator=data.rng(N, 'wide')); vector, value, _ = grouping.leading((q+q.T).fill_diagonal_(0), data.rng(1, 'search')); back += (vector.dtype, value.dtype) != (torch.float32,)*2
    finally:
        torch.linalg.eigh = true
    tell('extra, swaps', [('eigenvectors not solved in 64 bits', int(seen != [DOUBLE]*2)+back, 0, 'below'), ('units placed in another way than by brute force', other, 0, 'below'), ('most that one more swap would gain, share of the coupling', left, 1e-3, 'below')])


ALIKE = {'block': coupling.Size(1024, 512, 2048), 'move': coupling.Size(1024, 1024)}


def check_alike() -> None:
    """Not in the SPEC's list: is any group arm favoured by something hidden? The start phase must be the same to the last bit in every arm and version; coupling groups that are handed the random arm's own groups must train exactly like it."""
    S = Shape(width=32); d = tiny_data(S); wrong = more = unlike = 0; first = None; control = partners = 1.; true = grouping.coupled_labels
    def arm(name: str, version: str) -> Trainer:
        t = Trainer(Setting(name, 1, 1e-3, 1500, H=4, version=version, factor=.5 if name in ('CP0', 'R0') else None, report=False), d, S, sizes=ALIKE); t.seen = []; take = t.stream.take
        t.stream.take = lambda gpus, count: t.seen.append(take(gpus, count)) or t.seen[-1]; begin = t.w.flat.clone(); t.start(); t.first = [begin, t.w.flat.clone(), t.m.flat.clone(), t.v.flat.clone(), torch.cat([x.flatten() for x in t.seen]), torch.tensor([t.meter.u, t.done, sum(t.meter.sent.values())])]; return t
    def eight_rounds(t: Trainer) -> list:
        out = []
        for k in range(8):
            if k % 3 == 0:
                t.regroup()
            t.local_phase(); alpha = t.lead(); t.merge(alpha); out += [t.w.flat.clone(), t.m.flat.clone(), t.v.flat.clone(), alpha.flatten()]
        return out+[torch.cat([x.flatten() for x in t.seen]), t.unit]
    def matched(t: Trainer) -> tuple:
        """The first groups of an arm after 8 units of every layer were silenced by hand; all that was charged; the units without signal."""
        held, true = [], t.coupled; t.coupled = lambda kind: held.append(true(kind)) or held[-1]
        for l in range(4):
            t.w.b[l, torch.randperm(S.width, generator=data.rng(l, 'silent'))[:8]] = -1e4
        t.regroup(); return torch.empty(4, S.width, dtype=torch.int64).scatter_(1, t.unit, t.labels), (dict(t.meter.madds), dict(t.meter.sent)), (held[0].q.sum(1) == 0).view(4, -1)
    same = lambda x, y: len(x) == len(y) and all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(x, y))
    for version in ('V1', 'V2', 'V3'):
        for name in ('CP', 'R1', 'R2', 'LY', 'AN', 'CP0', 'R0', 'RI'):
            t = arm(name, version); first = first or t.first; wrong += not same(t.first, first)
        (z, paid, idle), (y, paid_too, idle_too) = matched(arm('CP', version)), matched(arm('RI', version)); partners = min(partners, float((z != y)[~idle].double().mean()))
        unlike += int(idle.sum()) < 32 or not torch.equal(idle, idle_too) or not torch.equal(z[idle], y[idle]) or paid != paid_too or any(int((row == g).sum()) != S.width//GPUS for row in y for g in range(GPUS))
        c, r = arm('CP', version), arm('R1', version); own = eight_rounds(arm('CP', version)); grouping.coupled_labels = lambda q, L, G, g: (grouping.random_labels(L, S.width, G, c.draws['random groups']), 7.)
        try:
            a, b = eight_rounds(c), eight_rounds(r)
        finally:
            grouping.coupled_labels = true
        more += not same(a, b); control = min(control, apart(own[-6], b[-6])); extra = {k for k in c.meter.madds if c.meter.madds[k] != r.meter.madds.get(k)} | {k for k in c.meter.sent if c.meter.sent[k] != r.meter.sent.get(k)}; more += extra != {'coupling', 'grouping'}
    tell('extra, arms treated alike', [('arms with another start phase, of 24', wrong, 0, 'below'), ('versions in which arm RI moves an idle unit, pays another sum than coupling groups or has groups of another size', unlike, 0, 'below'), ('live units with other partners than in the coupling groups, least share', partners, .4, 'above'), ('versions in which coupling groups with the groups of the random arm train otherwise, or pay for more than measuring', more, 0, 'below'), ('control: with their own groups the weights must differ', control, 1e-4, 'above')])


def check_broken() -> None:
    """Not in the SPEC's list: a run whose net is destroyed ends there, in every group arm. What it reached before counts as if nothing had happened, and the program goes on."""
    d = tiny_data(); wrong = 0
    for arm, version, change in (('CP', 'V2', 1e4), ('CP', 'V3', 1e4), ('RI', 'V2', math.nan), ('CP', 'V3', math.nan), ('R1', 'V1', math.nan), ('R1', 'V2', math.nan), ('LY', 'V2', math.nan)):
        def destroyed_after(limit: float) -> dict:
            t = Trainer(Setting(arm, 1, 1e-3, 400, H=8, version=version, report=False, score_every=5), d, TINY, sizes=SMALL_SIZES); entry = t.after_merge
            t.after_merge = lambda: entry() or (t.w.flat.mul_(change) if t.meter.u > limit else None); return t.run()
        try:
            r, whole = destroyed_after(100), destroyed_after(math.inf)
        except Exception as stop:                                       # the program would have stopped here
            wrong += 1; print('  ', arm, version, repr(stop)[:150]); continue
        before = lambda x: [(p['u'], p['devA'], p['devB']) for p in x['curve'] if p['u'] <= 100]; reach = lambda target: engine.work_to_target(r['curve'], 'devA', 0, target, 400)
        wrong += 'broken_down' not in r['events'][-1] or 'broken_down' in whole['events'][-1] or not 100 < r['u'] < 200 or len(before(r)) < 3 or before(r) != before(whole) or reach(0.) != r['curve'][0]['u'] or reach(1.01) is not None
    tell('extra, a run that breaks down', [('wrong answers', wrong, 0, 'below')])


# ---- check 8 and a look whether everything trains

def timed(argv: list) -> None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'; budget = float(argv[1]) if len(argv) > 1 else 10000.; arms = argv[2:] or ['OR']*5
    images = data.fashion(device) if argv[0] == 'real' else data.made_up(device=device); total = []
    print('images:', argv[0], '| budget', budget, 'u |', torch.cuda.get_device_name() if device == 'cuda' else 'CPU', flush=True)
    for seed, name in enumerate(arms, 1):
        arm, version, H, batch = (name.split(':')+['', '', ''])[:4]
        s = Setting(arm, seed, 1e-3, budget, H=int(H or 32), version=version or 'V2', batch=int(batch or (128 if arm == 'LS' else 512)), factor=.5 if arm in ('CP0', 'R0') else None)
        t = time.perf_counter(); r = Trainer(s, data.features(images, seed, 1568)).run(); total.append(time.perf_counter()-t)
        print(f'{name}: {total[-1]:.1f} s in all, {r["seconds"]:.1f} s of training, {r["updates"]} updates, {len(r["curve"])} scorings', flush=True)
    print(f'mean {sum(total)/len(total):.1f} s per run (limit of check 8: 150 s)', flush=True)


def parts() -> None:
    """Milliseconds of each part of a round on made-up images, four groups in turn, clock synchronised after every part. A look for slow places, not a speed of any arm."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'; d = data.features(data.made_up(device=device), 0, 1568)

    def clock(what, act, times=5):
        act(); sync(); t = time.perf_counter(); [act() for _ in range(times)]; sync(); print(f'   {what}: {(time.perf_counter()-t)/times*1e3:.1f} ms', flush=True)
    sync = torch.cuda.synchronize if device == 'cuda' else lambda: None
    t = Trainer(Setting('OR', 1, 1e-3, 1e4), d); clock('ordinary step', t.ordinary, 50); clock('new entry in the averages, scoring aside', lambda: [m.flat.lerp_(t.w.flat, .1) for m in t.means or [t.w.copy() for _ in range(3)]]); clock('scoring', lambda: [t.accuracy(t.w, 50000, 55000), t.accuracy(t.w, 55000, 60000)])
    t = Trainer(Setting('LS', 1, 1e-3, 1e4, H=8, batch=128), d); w = t.workers(); clock('local SGD, round of 8', lambda: t.local_sgd(w, 8, 128, 1e-3))
    for arm, version, H in (('R1', 'V1', 8), ('R1', 'V2', 8), ('R1', 'V2', 128), ('R1', 'V3', 32), ('LY', 'V2', 32)):
        t = Trainer(Setting(arm, 1, 1e-3, 1e4, H=H, version=version), d); print(arm, version, 'H', H); t.layer_groups() if arm == 'LY' else clock('new groups', t.regroup); clock('local phase', t.local_phase); clock('leaders', t.lead); alpha = t.lead(); clock('merge', lambda: t.merge(alpha*0))
    for version in ('V2', 'V3'):
        for times in (1, 4):
            t = Trainer(Setting('CP', 1, 1e-3, 1e4, version=version, coupling_times=times, report=False), d); t.move = start_weights(Shape(), 5, device); print('coupling', version, 'x', times); before = t.meter.u; t.regroup(); print(f'   {t.meter.u-before:.1f} u')
            hold = []; clock('coupling', lambda: hold.append(t.coupled(engine.KIND[version])) or hold.__delitem__(slice(0, -1)), 2); clock('grouping', lambda: grouping.coupled_labels(hold[0].q, 4, GPUS, data.rng(0, 'x')), 2)
            clock('eigenvectors alone', lambda: grouping.leading(hold[0].q, data.rng(0, 'x')), 2); r = grouping.random_labels(4, 1568, GPUS, data.rng(1, 'x'), device); clock('swaps from random groups alone', lambda: grouping.swap(hold[0].q, r, GPUS), 2); hold.clear()
    if device == 'cuda':
        print(f'most memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB')


def learn() -> None:
    """Made-up images only."""
    S = Shape(width=128); d = data.features(data.made_up((20000, 1000, 1000), noise=6.), 0, S.width)
    for arm, version, H in [('OR', '', 0), ('LS', '', 32), ('LS', 'outer', 32)]+[(a, v, h) for v in ('V1', 'V2', 'V3') for a in ('CP', 'R1', 'LY') for h in (8, 32)]+[('R2', 'V2', 8), ('CP0', 'V3', 8), ('R0', 'V3', 8), ('AN', 'V2', 8)]:
        s = Setting(arm, 1, 1e-3, 1500, H=H or 32, version=version if version.startswith('V') else 'V2', outer=version == 'outer', batch=128 if arm == 'LS' else 512, factor=.5 if arm in ('CP0', 'R0') else None)
        t = Trainer(s, d, S, sizes={'block': coupling.Size(4096, 1024, 8192), 'move': coupling.Size(4096, 4096)}); r = t.run(); last = r['curve'][-1]
        print(f'made-up images | {arm:3s} {version:5s} H {H:3d} | dev-A accuracy {last["devA"][1]:.3f} | {r["updates"]} updates | {r["seconds"]:.0f} s | extra share, beyond strength, halves own and other:', [[round(z, 2) for z in (sum(e['extra_share'])/2, sum(e['beyond_strength'])/2, e['halves']['own'], e['halves']['other'])] for e in r['events'] if 'halves' in e], '| last leader factors', [e['alpha'] for e in r['events'] if 'alpha' in e][-1:], flush=True)


def main(argc: int, *argv: str) -> int:
    if argc < 2:
        print(__doc__); return 2
    torch.manual_seed(0)
    if argv[1] == 'time':
        timed(list(argv[2:])); return 0
    if argv[1] in ('learn', 'parts'):
        {'learn': learn, 'parts': parts}[argv[1]](); return 0
    every = {'1': check_1, '2': check_2, '3': check_3, '4': check_4, '5': check_5, '6': check_6, '7': check_7, 'heads': check_heads, 'books': check_books, 'swap': check_swap, 'alike': check_alike, 'broken': check_broken}
    for k in (every if argv[1] == 'all' else argv[1:]):
        t = time.perf_counter(); every[k](); print(f'   {time.perf_counter()-t:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
