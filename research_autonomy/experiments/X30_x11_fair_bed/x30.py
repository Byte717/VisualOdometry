"""X30: a fair bed for X11's Design A ("real levels"), by RULES.md in this folder. Built from X27's x27.py (commit 80e734c); changes: group size G (16; 32 by the ladder),
alpha on 512 images, a lower grid of narrow rates in big-weight moves, common random numbers, window readings, a duplicate ordinary arm for the noise gate, the void gate as its own stage.
usage:
  python x30.py check                         self-checks at width 64 in 64 bits on made-up images, CPU
  python x30.py gate G ROWS.jsonl             stage 0: the narrow net (1568/G wide) alone; the bed is fair only if no run reaches T_A - 1 point
  python x30.py run G ROWS.jsonl REAL PLANTED  main stage on one GPU for the listed seeds, e.g. run 16 rows_a.jsonl 1,2,3 201,202
  python x30.py dryrun ROWS.jsonl             the main path on the CPU at width 64 with made-up images (tests program and judge only)
  python x30.py judge ROWS.jsonl [ROWS2 ...]  e of every arm, the controls and the marks, from the rows alone (CPU)
X11's modules come from ./x11 (iLab copy) or research_autonomy/code/x11, pinned by sha256. u = one ordinary step of 512 images."""
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
X11 = HERE/'x11' if (HERE/'x11').is_dir() else HERE.parent.parent/'code'/'x11'
sys.path.insert(0, str(X11))
import cost                                                                 # noqa: E402
import coupling                                                             # noqa: E402
import data                                                                 # noqa: E402
from data import rng                                                        # noqa: E402
from engine import Setting, Trainer                                         # noqa: E402
from net import Shape, Weights, adam, everything, forward, gradients, loss, rate_at  # noqa: E402
from cost import Meter                                                      # noqa: E402
from team import InTurn                                                     # noqa: E402

# ---- fixed by RULES.md
RATE, BATCH, OR_BUDGET = 2.5e-4, 128, 3900
W_OR, T_A = 7122.666666666675/5, .90825
POINTS = (.2, .5)
SEEDS = {'real': (1, 2, 3, 4, 5, 6), 'planted': (201, 202, 203, 204)}
WORK, COMMON, NARROW, SMOOTH, GAMMA, ALPHA_IMAGES = 300., 200, 32, 4, .125, 512
MOVES = (1.5625e-5, 6.25e-5, 2.5e-4, 1e-3)          # narrow rates as the move of a big weight per step; 2.5e-4 = one ordinary step
GROUPINGS = ('coupling', 'random', 'similar')
EVERY, N_MAX, PROBE, WINDOW = 16, 6000, 8192, 8     # readings every 16 steps; an arm's loss = mean of the last 8 readings (128 steps)
GATE_RATES, GATE_EPOCHS, GATE_MARGIN, TAUS, GATE_SCORES = (5e-4, 1e-3, 2e-3), 150, .010, (30, 100, 300), 200
KILL, SECONDS, PC_BAR, RATIO, NOISE_GATE, EQUAL = .11, .26, .22, 1.1, .075, 1e-9   # noise gate: false WORKS <= .05 over 24 cells for sigma <= .075 (power.out.txt section 7)
PINNED = {'cost.py': '096785f1d78245f2991e277ccd800537112e6c3416f4bbb1d1d56cc7b901a15c', 'coupling.py': '4a08afc17b9df314dd68743730e33ec499fc02cac3def555b6e25d22522cc591', 'data.py': '4ecd08696aadb28fe392df0b411cdcaa4e3629e3ac3f8958691d7edd9a261bcc',
          'engine.py': '8c6701dc5daf640f512a4547c989456e14b0f68fffa908a0734d1d642421e77b', 'grouping.py': '922f127aea9a7abda4c3665f7340338b7c502db3080ef3ebae84b749602de02e', 'leaders.py': '9d6f59d9d5cfe5c8434e7655554c154adc5d2e5af34e06ce1e7c645004afdeb6',
          'local.py': '161b56282719f106231fdf753ef76a931bd3ba4bf7ef6a5bac6fdf840f1effe7', 'net.py': '6ba0ad3473f7f4e37dd2d90ae7a5bd7631d11841f5a1286d62ccf60b613dae84', 'team.py': '4cd865700929ee3c28d5f60a8a4e8c080c74d6212db4ca3d095e6b11c2f832f1'}
QUARTER, WHOLE = (0, 1, 3, 5, 7), (2, 4, 6, 8)       # narrow tensors [Z0, zb0, Z1, zb1, Z2, zb2, Z3, zb3, ZU]: P passes the first on undivided, the second divided by G


class Config:
    def __init__(self, g=16, width=1568, w_or=W_OR, work=WORK, common=COMMON, n_max=N_MAX, every=EVERY, probe=PROBE, coupling_times=4, or_budget=OR_BUDGET, gate_epochs=GATE_EPOCHS, alpha_images=ALPHA_IMAGES):
        self.g, self.shape, self.or_budget, self.w_or, self.work, self.common, self.n_max, self.every, self.probe = g, Shape(width=width), or_budget, w_or, work, common, n_max, every, probe
        self.coupling_times, self.gate_epochs, self.alpha_images = coupling_times, gate_epochs, alpha_images


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- two levels: groups of g units per layer and the maps between the big net and its narrow copy

class Levels:
    def __init__(self, shape: Shape, groups: list):
        self.shape, self.g = shape, groups[0].shape[1]; self.k = shape.width//self.g
        self.order = [x.flatten() for x in groups]; self.inv = [torch.argsort(o) for o in self.order]
        for o in self.order:
            if not torch.equal(torch.sort(o).values, torch.arange(shape.width, device=o.device)):
                raise ValueError('groups must cover every unit of a layer once')

    def restrict(self, w: Weights) -> list:
        """R: mean over receivers of the sum over senders; biases averaged; output weights summed over senders."""
        k, g, o, L = self.k, self.g, self.order, self.shape.layers
        Z = [w.W[0][o[0]].view(k, g, -1).mean(1), w.b[0][o[0]].view(k, g).mean(1)]
        for l in range(1, L):
            Z += [w.W[l][o[l]][:, o[l-1]].view(k, g, k, g).sum(3).mean(1), w.b[l][o[l]].view(k, g).mean(1)]
        return Z+[w.U[o[L-1]].view(k, g, -1).sum(1)]

    def prolong(self, dZ: list) -> Weights:
        """P: a narrow change goes to every member weight, divided by the size of the sender group (g; 1 for the fixed input features). R P = identity."""
        shape, g, inv, L = self.shape, self.g, self.inv, self.shape.layers
        d = Weights(shape, torch.zeros(shape.size, dtype=dZ[0].dtype, device=dZ[0].device))
        d.W[0] = dZ[0].repeat_interleave(g, 0)[inv[0]]; d.b[0] = dZ[1].repeat_interleave(g)[inv[0]]
        for l in range(1, L):
            d.W[l] = (dZ[2*l]/g).repeat_interleave(g, 0).repeat_interleave(g, 1)[inv[l]][:, inv[l-1]]; d.b[l] = dZ[2*l+1].repeat_interleave(g)[inv[l]]
        d.U.copy_((dZ[-1]/g).repeat_interleave(g, 0)[inv[L-1]]); return d

    def adjoint(self, gr: list) -> list:
        """P^T of a big gradient in the order of Weights.rows (W0, b0, ..., U)."""
        k, g, o, L = self.k, self.g, self.order, self.shape.layers
        out = [gr[0][o[0]].view(k, g, -1).sum(1), gr[1][o[0]].view(k, g).sum(1)]
        for l in range(1, L):
            out += [gr[2*l][o[l]][:, o[l-1]].view(k, g, k, g).sum((1, 3))/g, gr[2*l+1][o[l]].view(k, g).sum(1)]
        return out+[gr[-1][o[L-1]].view(k, g, -1).sum(1)/g]


def narrow_out(Z: list, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    h = torch.addmm(Z[1], x, Z[0].T).relu()
    for l in range(1, len(Z)//2):
        h = torch.addmm(Z[2*l+1], h, Z[2*l].T).relu()
    return torch.addmm(c, h, Z[-1])


def narrow_madds(shape: Shape, g: int) -> int:
    n, k, C, L = shape.width, shape.width//g, shape.outputs, shape.layers; fwd = n*k+(L-1)*k*k+k*C
    return fwd+k*C+(L-1)*k*k+fwd


class Costs:
    def __init__(self, shape: Shape, g: int, alpha_images: int = ALPHA_IMAGES):
        unit = 512*cost.step(shape, everything(shape)); self.unit = unit
        self.big = BATCH*cost.step(shape, everything(shape))/unit; self.narrow = BATCH*narrow_madds(shape, g)/unit
        self.forward = alpha_images*cost.forward(shape)/unit; self.maps = 2*shape.size/unit
        self.cycle = SMOOTH*self.big+(NARROW+1)*self.narrow+2*self.forward+self.maps


def cycles_in(cfg: Config) -> int:
    """The largest number of cycles within cfg.work (with the first cycle's own big gradient) such that 4C + common is a multiple of the reading step, so the arm's readings fall on the reference's scorings."""
    K = Costs(cfg.shape, cfg.g, cfg.alpha_images); C = int((cfg.work-K.big)//K.cycle)
    while (SMOOTH*C+cfg.common) % cfg.every:
        C -= 1
    return C


# ---- groups

def match(A: torch.Tensor, g: torch.Generator) -> list:
    """Heavy-edge matching (X27): random order, dead rows last; each free one takes its free partner of largest affinity (ties at random)."""
    m = len(A); A = A.double().cpu().clone(); dead = (A.fill_diagonal_(0) == 0).all(1); A = A+1e-12*torch.rand(m, m, generator=g, dtype=torch.float64); A = (A+A.T)/2; A.fill_diagonal_(-math.inf)
    free = torch.ones(m, dtype=torch.bool); pairs = []; order = torch.randperm(m, generator=g)
    for i in torch.cat([order[~dead[order]], order[dead[order]]]).tolist():
        if not free[i]:
            continue
        free[i] = False; j = int(A[i].masked_fill(~free, -math.inf).argmax()); free[j] = False; pairs.append((i, j))
    return pairs


def clusters(A: torch.Tensor, size: int, g: torch.Generator) -> torch.Tensor:
    """Pair repeatedly (aggregation multigrid) until groups have `size` units; affinity of two clusters = sum of their cross affinities. Returns (m/size) x size unit numbers."""
    B = A.double().cpu().clone(); B.fill_diagonal_(0); cl = torch.arange(len(B))[:, None]
    while cl.shape[1] < size:
        p = torch.tensor(match(B, g)); f = p.flatten(); B = B[f][:, f].view(len(p), 2, len(p), 2).sum((1, 3)); B.fill_diagonal_(0)
        cl = torch.cat([cl[p[:, 0]], cl[p[:, 1]]], 1)
    return cl


def similar(w: Weights) -> list:
    L, out = w.shape.layers, []
    for l in range(L):
        v = torch.cat([w.W[l], w.b[l][:, None], (w.W[l+1].T if l < L-1 else w.U)], 1).double(); u = v/v.norm(dim=1, keepdim=True).clamp_min(1e-300)
        out.append((u@u.T).fill_diagonal_(0))
    return out


def groups_of(kind: str, t: Trainer, cfg: Config, seed: int, point: float) -> tuple[list, float]:
    shape, n, L, dev = t.shape, t.shape.width, t.shape.layers, t.w.flat.device; g = rng(seed, f'x30 {kind} groups {point}')
    if kind == 'random':
        return [torch.randperm(n, generator=g).view(-1, cfg.g).to(dev) for _ in range(L)], 0.
    if kind == 'similar':
        return [clusters(A, cfg.g, g).to(dev) for A in similar(t.w)], L*n*(2*n+1)*(n+1)/Costs(shape, cfg.g).unit
    meter = Meter(shape, 1); size = coupling.SIZES['block'].times(cfg.coupling_times)
    q = coupling.measure('block', size, t.w, t.w, t.data, rng(seed, f'x30 coupling {point}'), InTurn(meter)).q
    return [clusters(q[l*n:(l+1)*n, l*n:(l+1)*n], cfg.g, g).to(dev) for l in range(L)], meter.u


def recovered(found: list, true: list) -> float:
    hit = tot = 0
    for f, t in zip(found, true):
        truth = {tuple(sorted(r)) for r in t.tolist()}; hit += sum(tuple(sorted(r)) in truth for r in f.tolist()); tot += len(f)
    return hit/tot


# ---- ordinary training, snapshots, scoring

def trainer(d: data.Data, seed: int, cfg: Config) -> Trainer:
    return Trainer(Setting('OR', seed, RATE, cfg.or_budget, batch=BATCH), d, cfg.shape)


def snapshot(t: Trainer) -> dict:
    return {'w': t.w.flat.clone(), 'm': t.m.flat.clone(), 'v': t.v.flat.clone(), 'done': t.done, 'draw': t.stream.draw.get_state(), 'waiting': t.stream.waiting.clone(), 'madds': Counter(t.meter.madds)}


def restore(t: Trainer, s: dict) -> None:
    t.w.flat.copy_(s['w']); t.m.flat.copy_(s['m']); t.v.flat.copy_(s['v']); t.done = s['done']; t.stream.draw.set_state(s['draw']); t.stream.waiting = s['waiting'].clone(); t.meter.madds = Counter(s['madds'])


def big_step(t: Trainer) -> tuple:
    """One ordinary step exactly as Trainer.ordinary (checked bit for bit), from the trainer's own image stream, returning images and gradient."""
    images = t.stream.take(1, t.s.batch)[0]; t.done += 1; span = everything(t.shape); bias = t.bias
    g = gradients(t.w, t.data.x[images], t.data.t[images], span, bias=bias); kept = [x.clone() for x in g]
    adam(t.w.rows(span, bias), g, t.m.rows(span, bias), t.v.rows(span, bias), t.done, rate_at(t.s.rate, t.done))
    t.meter.work('steps', len(images)*cost.step(t.shape, span)); return images, kept


@torch.no_grad()
def scores(out, d: data.Data, rows: torch.Tensor) -> tuple[float, float]:
    total, right = 0., 0
    for r in rows.split(4096):
        o = out(d.x[r]); total += float(loss(o, d.t[r], Shape()))*len(r); right += int((o.argmax(1) == d.t[r].argmax(1)).sum())
    return total/len(rows), right/len(rows)


def big_scores(t: Trainer, rows):
    return scores(lambda x: forward(t.w, x)[1], t.data, rows)


def side_stream(t: Trainer, seed: int, point: float, purpose: str) -> data.Stream:
    """A second image stream for everything that is not an ordinary step (common random numbers: the ordinary steps of every arm use the reference's own stream)."""
    s = data.Stream(seed, t.data.sizes[0], t.data.x.device); s.draw = rng(seed, f'x30 {purpose} {point}'); return s


def readings(t: Trainer, rows: dict, cfg: Config, out: dict, n: int) -> None:
    """The last WINDOW readings of an arm: at common steps common-112, ..., common (every 16)."""
    if n >= cfg.common-(WINDOW-1)*cfg.every and (cfg.common-n) % cfg.every == 0:
        dev, probe = big_scores(t, rows['dev']), big_scores(t, rows['probe']); out.setdefault('readings', []).append([n, dev[0], dev[1], probe[0]])


# ---- one V-cycle arm, the duplicate ordinary arm, the reference

def v_arm(t: Trainer, snap: dict, lev: Levels, move: float, cfg: Config, rows: dict, seed: int, point: float) -> dict:
    restore(t, snap); shape, x, y = t.shape, t.data.x, t.data.t; K = Costs(shape, cfg.g, cfg.alpha_images); c = t.w.c; C_max = cycles_in(cfg); side = side_stream(t, seed, point, 'side')
    if t.bias:
        raise RuntimeError('the output biases must be fixed at a save point')
    Zm = Zv = None; steps = 0; used = 0.; C = 0; alphas = 0; last = None; start = time.perf_counter()
    while C < C_max:
        if last is None:                                            # first cycle: a big gradient of its own for tau, on side images, counted
            images = side.take(1, BATCH)[0]; last = (images, [gg.clone() for gg in gradients(t.w, x[images], y[images], everything(shape))]); used += K.big
        z0 = lev.restrict(t.w); Z = [z.clone().requires_grad_() for z in z0]
        if Zm is None:
            Zm, Zv = [torch.zeros_like(z) for z in z0], [torch.zeros_like(z) for z in z0]
        images, gr = last
        tau = [a-b for a, b in zip(torch.autograd.grad(loss(narrow_out(Z, x[images], c), y[images], shape), Z), lev.adjoint(gr))]
        for _ in range(NARROW):
            images = side.take(1, BATCH)[0]
            obj = loss(narrow_out(Z, x[images], c), y[images], shape)-GAMMA*sum((a*z).sum() for a, z in zip(tau, Z))
            gz = list(torch.autograd.grad(obj, Z)); steps += 1
            if not all(q.is_contiguous() for q in gz):
                raise RuntimeError('a narrow gradient is not contiguous')
            with torch.no_grad():                                   # every big weight moves by about `move` per narrow step
                for part, r in ((QUARTER, move), (WHOLE, move*cfg.g)):
                    adam([Z[i].detach() for i in part], [gz[i] for i in part], [Zm[i] for i in part], [Zv[i] for i in part], steps, rate_at(r, steps))
        delta = lev.prolong([z.detach()-z_ for z, z_ in zip(Z, z0)]); images = side.take(1, cfg.alpha_images)[0]
        with torch.no_grad():
            L0 = float(loss(forward(t.w, x[images])[1], y[images], shape)); L1 = float(loss(forward(Weights(shape, t.w.flat+delta.flat), x[images])[1], y[images], shape))
            if L1 < L0:
                t.w.flat.add_(delta.flat); alphas += 1
        for _ in range(SMOOTH):
            last = big_step(t)
        used += K.cycle; C += 1
    out = {}
    for n in range(1, cfg.common+1):
        big_step(t); readings(t, rows, cfg, out, n)
    return {'C': C, 'common': cfg.common, 'work_u': used, 'alpha_ones': alphas, 'narrow_steps': steps, 'big_steps': SMOOTH*C+cfg.common, **out, 'seconds': time.perf_counter()-start}


def duplicate(t: Trainer, snap: dict, cfg: Config, rows: dict, seed: int, point: float) -> dict:
    """Noise gate: 4C + common ordinary steps from the save point on another image order, read like an arm. Its e is pure measurement noise."""
    restore(t, snap); C = cycles_in(cfg); t.stream = side_stream(t, seed, point, 'duplicate'); out = {}; start = time.perf_counter()
    for n in range(1, SMOOTH*C+cfg.common+1):
        t.ordinary(); readings(t, rows, cfg, out, n-SMOOTH*C)
    t.stream = data.Stream(seed, t.data.sizes[0], t.data.x.device)          # put back a stream object; restore() sets its state
    return {'C': C, 'common': cfg.common, 'big_steps': SMOOTH*C+cfg.common, **out, 'seconds': time.perf_counter()-start}


def reference(t: Trainer, snap: dict, cfg: Config, rows: dict) -> dict:
    restore(t, snap); out = []; start = time.perf_counter()
    for n in range(cfg.n_max+1):
        if n % cfg.every == 0:
            dev, probe = big_scores(t, rows['dev']), big_scores(t, rows['probe']); out.append([n, dev[0], dev[1], probe[0]])
        if n < cfg.n_max:
            t.ordinary()
    return {'curve': out, 'seconds': time.perf_counter()-start}


def planted_start(shape: Shape, g: int, seed: int, device, dtype) -> tuple[Weights, list]:
    """A narrow net (width/g) with He initialisation, every unit copied g times at random places."""
    n, k, L, C = shape.width, shape.width//g, shape.layers, shape.outputs; r = rng(seed, 'x30 planted start')
    Z = [torch.randn(k, n, generator=r, dtype=torch.float64)*math.sqrt(2/n), torch.zeros(k, dtype=torch.float64)]
    for _ in range(1, L):
        Z += [torch.randn(k, k, generator=r, dtype=torch.float64)*math.sqrt(2/k), torch.zeros(k, dtype=torch.float64)]
    Z += [torch.randn(k, C, generator=r, dtype=torch.float64)*math.sqrt(2/k)]
    true = [torch.randperm(n, generator=r).view(k, g).to(device) for _ in range(L)]
    return Levels(shape, true).prolong([z.to(device, dtype) for z in Z]), true


def gate_run(d: data.Data, seed: int, rate: float, cfg: Config, rows: dict) -> dict:
    """The narrow net (width/g) alone for cfg.gate_epochs epochs; averaged weights as X11 (a copy at the first scoring at or after 32 u); output biases in the first 2% of the steps."""
    shape, g = cfg.shape, cfg.g; n, k, L, C = shape.width, shape.width//g, shape.layers, shape.outputs; dev = d.x.device; K = Costs(shape, g); r = rng(seed, 'x30 gate start')
    Z = [torch.randn(k, n, generator=r, dtype=torch.float64)*math.sqrt(2/n), torch.zeros(k, dtype=torch.float64)]
    for _ in range(1, L):
        Z += [torch.randn(k, k, generator=r, dtype=torch.float64)*math.sqrt(2/k), torch.zeros(k, dtype=torch.float64)]
    Z = [z.to(dev, d.x.dtype).requires_grad_() for z in Z+[torch.randn(k, C, generator=r, dtype=torch.float64)*math.sqrt(2/k)]]
    c = torch.zeros(C, dtype=d.x.dtype, device=dev, requires_grad=True); stream = data.Stream(seed, d.sizes[0], dev)
    steps = cfg.gate_epochs*d.sizes[0]//BATCH; every = max(1, steps//GATE_SCORES); m = [torch.zeros_like(z) for z in Z+[c]]; v = [torch.zeros_like(z) for z in Z+[c]]
    ema = {tau: [z.detach().clone() for z in Z] for tau in TAUS}; curve = []; last_u = 0.; started = False; start = time.perf_counter()
    for s in range(1, steps+1):
        images = stream.take(1, BATCH)[0]; params = Z+([c] if s <= .02*steps else [])
        grads = list(torch.autograd.grad(loss(narrow_out(Z, d.x[images], c), d.t[images], shape), params))
        with torch.no_grad():
            adam([p.detach() for p in params], grads, m[:len(params)], v[:len(params)], s, rate_at(rate, s))
        if s % every == 0 or s == steps:
            u = s*K.narrow; row = [u]
            with torch.no_grad():
                for tau in TAUS:
                    a = 1-math.exp(-(u-last_u)/tau) if started else 1.
                    for e, z in zip(ema[tau], Z):
                        e.add_(a*(z.detach()-e))
                    row.append(scores(lambda xx: narrow_out(ema[tau], xx, c.detach()), d, rows['dev'])[1])
                row.append(scores(lambda xx: narrow_out(Z, xx, c.detach()), d, rows['dev'])[1])
            curve.append(row); last_u = u; started = started or u >= 32
    return {'curve': curve, 'steps': steps, 'seconds': time.perf_counter()-start}


# ---- checks

def checks(d: data.Data, cfg: Config, tol: float, bits: float = 0.) -> dict:
    shape, dev, dt, g = cfg.shape, d.x.device, d.x.dtype, cfg.g; out = {}; r = rng(7, 'x30 check'); k = shape.width//g
    lev = Levels(shape, [torch.randperm(shape.width, generator=r).view(k, g).to(dev) for _ in range(shape.layers)]); zero = Weights(shape, torch.zeros(shape.size, device=dev, dtype=dt))
    dZ = [torch.randn(z.shape, generator=r, dtype=torch.float64).to(dev, dt) for z in lev.restrict(zero)]
    out['R P = I'] = max(float((a-b).abs().max()/b.abs().max()) for a, b in zip(lev.restrict(lev.prolong(dZ)), dZ))
    G = [torch.randn(q.shape, generator=r, dtype=torch.float64).to(dev, dt) for q in zero.rows(everything(shape))]; P = lev.prolong(dZ).rows(everything(shape))
    left = sum(float((a*b).sum()) for a, b in zip(P, G)); right = sum(float((a*b).sum()) for a, b in zip(dZ, lev.adjoint(G))); out['adjoint'] = abs(left-right)/sum(float((a*b).abs().sum()) for a, b in zip(P, G))
    big, true = planted_start(shape, g, 9, dev, dt); lt = Levels(shape, true); Z = lt.restrict(big); rows = torch.arange(256, device=dev)
    o1, o2 = forward(big, d.x[rows])[1], narrow_out(Z, d.x[rows], big.c); out['copy logits'] = float((o1-o2).abs().max()/o2.abs().max().clamp_min(1e-30))
    gf = gradients(big, d.x[rows], d.t[rows], everything(shape)); Zg = [z.clone().requires_grad_() for z in Z]
    gc = torch.autograd.grad(loss(narrow_out(Zg, d.x[rows], big.c), d.t[rows], shape), Zg); out['tau on a copy'] = max(float((a-b).abs().max()/a.abs().max().clamp_min(1e-30)) for a, b in zip(gc, lt.adjoint(gf)))
    found = clusters(similar(big)[1], g, r); out['similar groups find a copy'] = 1-recovered([found], [true[1].cpu()])
    t = trainer(d, 3, cfg)
    for _ in range(int(.02*cfg.or_budget/Costs(shape, g).big)+3):
        t.ordinary()
    s = snapshot(t); [t.ordinary() for _ in range(5)]; a = t.w.flat.clone(); restore(t, s); [big_step(t) for _ in range(5)]
    out['big step = ordinary (bits)'] = float((t.w.flat-a).abs().max()); restore(t, s); [t.ordinary() for _ in range(5)]; out['restore (bits)'] = float((t.w.flat-a).abs().max())
    bad = {k_: v for k_, v in out.items() if not (v <= (bits if 'bits' in k_ else tol))}; out['passed'] = not bad; out['failed'] = sorted(bad); return out


# ---- run

def emit(f, row: dict) -> None:
    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps({k: v for k, v in row.items() if k not in ('curve',)})[:300], flush=True)


def key(r: dict) -> tuple:
    return tuple(r.get(k) for k in ('kind', 'bed', 'seed', 'point', 'grouping', 'move'))


def bed(f, kind: str, seeds: tuple, images: data.Images, cfg: Config, done: dict) -> None:
    for seed in seeds:
        d = data.features(images, seed, cfg.shape.width); t = trainer(d, seed, cfg); true = None
        if kind == 'planted':
            big, true = planted_start(cfg.shape, cfg.g, seed, d.x.device, d.x.dtype); t.w.flat.copy_(big.flat)
        rows = {'dev': torch.arange(d.sizes[0], d.sizes[0]+d.sizes[1], device=d.x.device), 'probe': torch.randperm(d.sizes[0], generator=rng(seed, 'x27 probe'))[:cfg.probe].to(d.x.device)}
        for point in POINTS:
            while t.meter.u < point*cfg.w_or:
                t.ordinary()
            snap = snapshot(t); base = big_scores(t, rows['dev']); at = {'bed': kind, 'seed': seed, 'point': point}
            digest = hashlib.sha256(t.w.flat.detach().cpu().numpy().tobytes()).hexdigest(); old = done.get(('save', kind, seed, point, None, None))
            if old is None:
                emit(f, {'kind': 'save', **at, 'g': cfg.g, 'u': t.meter.u, 'updates': t.done, 'dev_loss': base[0], 'dev_acc': base[1], 'w_sha256': digest})
            elif old['w_sha256'] != digest or old['updates'] != t.done:
                raise SystemExit(f'continued run: the save point {at} differs from the one written before; stop')
            if ('reference', kind, seed, point, None, None) not in done:
                emit(f, {'kind': 'reference', **at, **reference(t, snap, cfg, rows)})
            if kind == 'real' and ('duplicate', kind, seed, point, None, None) not in done:
                emit(f, {'kind': 'duplicate', **at, **duplicate(t, snap, cfg, rows, seed, point)})
            for gname in GROUPINGS:
                todo = [m for m in MOVES+((0.,) if gname == 'random' else ()) if ('arm', kind, seed, point, gname, m) not in done]
                if not todo and ('groups', kind, seed, point, gname, None) in done:
                    continue
                restore(t, snap); grp, gu = groups_of(gname, t, cfg, seed, point); lev = Levels(cfg.shape, grp)
                if ('groups', kind, seed, point, gname, None) not in done:
                    emit(f, {'kind': 'groups', **at, 'grouping': gname, 'work_u': gu, 'recovered': recovered(grp, true) if true else None})
                for m in todo:
                    emit(f, {'kind': 'arm', **at, 'grouping': gname, 'move': m, **v_arm(t, snap, lev, m, cfg, rows, seed, point)})
            restore(t, snap)
        del t, d
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def setup(path: str, dry: bool, g: int):
    if dry:
        torch.set_default_dtype(torch.float64); dev, cfg = 'cpu', Config(g=g, width=64, w_or=40., work=8., common=128, n_max=320, every=16, probe=512, coupling_times=1, or_budget=100, gate_epochs=1, alpha_images=128)
    else:
        dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; cfg = Config(g=g)
    files = {p.name: sha(p) for p in sorted(X11.glob('*.py'))}; files['x30.py'] = sha(HERE/'x30.py')
    if not dry and any(files.get(k) != v for k, v in PINNED.items()):
        raise SystemExit(f'X11 modules differ from the committed ones: stop {files}')
    done = {key(r): r for r in map(json.loads, filter(str.strip, open(path)))} if Path(path).exists() else {}
    Path(path).parent.mkdir(parents=True, exist_ok=True); images = data.made_up((6000, 500, 500), dtype=torch.float64) if dry else data.fashion(dev)
    return dev, cfg, files, done, images


def start_row(f, dry, cfg, files, what):
    emit(f, {'kind': 'start', 'what': what, 'dry': dry, 'g': cfg.g, 'when': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'host': __import__('socket').gethostname(), 'gpu': 'cpu' if dry else torch.cuda.get_device_name(0),
             'torch': torch.__version__, 'files': files, 'costs': vars(Costs(cfg.shape, cfg.g, cfg.alpha_images)), 'C': cycles_in(cfg)})


def gate(g: int, path: str, dry: bool = False, rates: tuple = GATE_RATES, epochs: int = GATE_EPOCHS, seeds: tuple = None) -> int:
    """Stage 0; also its pre-registered extensions (RULES 9: a late best -> the same setting for twice the epochs; the top rate best -> 4e-3)."""
    dev, cfg, files, done, images = setup(path, dry, g); cfg.gate_epochs = epochs if not dry else 1
    with open(path, 'a') as f:
        start_row(f, dry, cfg, files, f'gate rates {rates} epochs {epochs}')
        for seed in (seeds or SEEDS['real'][:3]):
            d = data.features(images, seed, cfg.shape.width); rows = {'dev': torch.arange(d.sizes[0], d.sizes[0]+d.sizes[1], device=d.x.device)}
            for r in rates:
                if ('gate', None, seed, None, epochs, r) not in done:
                    emit(f, {'kind': 'gate', 'g': g, 'seed': seed, 'move': r, 'grouping': epochs, 'epochs': epochs, **gate_run(d, seed, r, cfg, rows)})
            del d
        emit(f, {'kind': 'end', 'what': 'gate', 'when': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    print(json.dumps(judge_gate([json.loads(x) for x in open(path) if x.strip()], g))); return 0


def run(g: int, path: str, real: tuple, planted: tuple, dry: bool = False) -> int:
    dev, cfg, files, done, images = setup(path, dry, g)
    with open(path, 'a') as f:
        start_row(f, dry, cfg, files, f'run real {real} planted {planted}')
        c = checks(data.features(images, 1, cfg.shape.width), cfg, 1e-9 if dry else 1e-4, 0. if dry else 1e-6); emit(f, {'kind': 'check', **c})
        if not c['passed']:
            print('CHECKS FAILED: stop'); return 4
        bed(f, 'real', real, images, cfg, done); bed(f, 'planted', planted, images, cfg, done)
        emit(f, {'kind': 'end', 'what': 'run', 'when': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    return 0


# ---- judge (RULES.md sections 3 to 5)

def judge_gate(rows: list, g: int) -> dict:
    """Fair bed only if no gate run, at no tau and not with raw weights, has two scorings in a row at or above T_A - margin; all 9 first runs finished;
    and the two guards of RULES 9 are met: a run whose best accuracy lies in the last 20% of its scorings has an extension (twice the epochs) on the same seed and rate,
    and if the setting with the highest mean best accuracy uses the top rate (2e-3), rate 4e-3 has run on all three seeds. Extensions count for hits too."""
    bar = T_A-GATE_MARGIN; hits = []; best = 0.; late = []; per = {}; G = [r for r in rows if r['kind'] == 'gate' and r['g'] == g]
    for r in G:
        ep = r.get('epochs', GATE_EPOCHS); top = 0.
        for j in range(len(TAUS)+1):
            acc = [c[1+j] for c in r['curve']]; top = max(top, max(acc)); best = max(best, max(acc))
            if any(acc[i] >= bar and acc[i-1] >= bar for i in range(1, len(acc))):
                hits.append((r['seed'], r['move'], ep, (TAUS+('raw',))[j]))
            if ep == GATE_EPOCHS and int(np.argmax(acc)) >= .8*len(acc):
                late.append((r['seed'], r['move']))
        per.setdefault(r['move'], []).append(top)
    late = sorted(set(late)); extended = {(r['seed'], r['move']) for r in G if r.get('epochs', GATE_EPOCHS) > GATE_EPOCHS}
    first = sum(r.get('epochs', GATE_EPOCHS) == GATE_EPOCHS and r['move'] in GATE_RATES for r in G)
    top_rate = max((m for m in per if m in GATE_RATES), key=lambda m: np.mean(per[m])) if per else None
    need_4e3 = top_rate == max(GATE_RATES); has_4e3 = sum(r['move'] == 4e-3 for r in G) >= 3
    guards = all(x in extended for x in late) and (not need_4e3 or has_4e3)
    return {'g': g, 'runs': len(G), 'bar': bar, 'best accuracy of any run': best, 'runs reaching the bar': hits, 'late best (needs extension)': late, 'extended': sorted(extended),
            'best rate by mean best accuracy': top_rate, 'needs 4e-3': need_4e3, 'has 4e-3': has_4e3, 'guards met': guards, 'fair': first == 3*len(GATE_RATES) and not hits and guards}


def decreasing_fit(y: list) -> list:
    blocks = []
    for v in y:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            a, b = blocks.pop(), blocks.pop(); blocks.append([(a[0]*a[1]+b[0]*b[1])/(a[1]+b[1]), a[1]+b[1]])
    return [v for v, k in blocks for _ in range(k)]


def window(curve: list, col: int) -> tuple:
    """The reference read like an arm: at each scoring, the mean of the last WINDOW scorings (fewer at the start)."""
    ns, y = [c[0] for c in curve], [c[col] for c in curve]; return ns, [float(np.mean(y[max(0, i-WINDOW+1):i+1])) for i in range(len(y))]


def cut_fit(curve: list, col: int):
    """The windowed reference up to its lowest point (first if tied), and its non-increasing fit. None if not finite."""
    ns, y = window(curve, col)
    if not all(map(math.isfinite, y)):
        return None
    i = min(range(len(y)), key=lambda j: (y[j], j)); return ns[:i+1], decreasing_fit(y[:i+1])


def crossing(ns: list, fit: list, level: float) -> tuple[float, str]:
    if not math.isfinite(level):
        return 0., 'not finite'
    if level < fit[-1]:
        return float(ns[-1]), 'lower bound'
    i = next(i for i, v in enumerate(fit) if v <= level)
    if i == 0:
        return 0., 'exact'
    a, b = fit[i-1], fit[i]; return float(ns[i-1]+(ns[i]-ns[i-1])*(a-level)/(a-b)), 'exact'


def median_b(cells: list) -> tuple[float, bool]:
    if any(not math.isfinite(c[0]) for c in cells):
        return math.nan, False
    s = sorted(cells, key=lambda c: c[0]); n = len(s)
    if n % 2:
        mid = s[n//2]; return mid[0], mid[1] and all(ex or v >= mid[0] for v, ex in cells)
    a, b = s[n//2-1], s[n//2]; v = (a[0]+b[0])/2; return v, a[1] and b[1] and all(ex or x >= b[0] for x, ex in cells)


def at_least(v: tuple, thr: float):
    if v is None or not math.isfinite(v[0]):
        return None
    return True if v[0] >= thr else (False if v[1] else None)


def beats(c: tuple, r: tuple):
    if c is None or r is None or not (math.isfinite(c[0]) and math.isfinite(r[0])):
        return None
    thr = RATIO*max(r[0], 0.)
    if c[0] >= thr and r[1]:
        return True
    if c[0] < thr and c[1]:
        return False
    return None


def judge(paths: list) -> int:
    rows = [json.loads(x) for p in paths for x in open(p) if x.strip()]; by = lambda **k: [r for r in rows if all(r.get(a) == b for a, b in k.items())]
    gs = {r['g'] for r in by(kind='save')}
    if len(gs) != 1:
        raise SystemExit(f'one group size per judgement: {gs}')
    g = gs.pop(); count = Counter(key(r) for r in rows if r['kind'] in ('save', 'reference', 'duplicate', 'groups', 'arm')); dup = {k: v for k, v in count.items() if v > 1}
    nr, npl = len(SEEDS['real']), len(SEEDS['planted']); want = {'save': 2*(nr+npl), 'reference': 2*(nr+npl), 'duplicate': 2*nr, 'groups': 6*(nr+npl), 'arm': 2*(nr+npl)*(3*len(MOVES)+1)}
    have = Counter(k[0] for k in count); ends = by(kind='end', what='run'); checks_ok = bool(by(kind='check')) and all(r['passed'] for r in by(kind='check'))
    complete = not dup and all(have[k] == v for k, v in want.items()) and len(ends) >= 1 and checks_ok
    print(f'groups of {g}; rows {dict(have)} (want {want}); duplicates {len(dup)}; end rows {len(ends)}; checks passed {checks_ok}: {"COMPLETE" if complete else "INCOMPLETE: no marks"}')
    out = {'g': g, 'complete': complete, 'yardstick': {}, 'e': [], 'best': {}, 'controls': {}, 'marks': {}, 'notes': []}
    if not complete:
        out['marks'] = {'design (Mark 1)': 'INCOMPLETE', 'coupling (Mark 2)': 'INCOMPLETE'}; json.dump(out, open(Path(paths[0]).with_name('judge.json'), 'w'), indent=1, default=str)
        print('VERDICT: INCOMPLETE'); return 0
    Cs, commons = {r['C'] for r in by(kind='arm')}, {r['common'] for r in by(kind='arm')}
    if len(Cs) != 1 or len(commons) != 1:
        raise SystemExit(f'cycles or common steps differ between arms: {Cs} {commons}')
    C, common = Cs.pop(), commons.pop(); n_of = lambda e: common+SMOOTH*C+e*NARROW*C; e_of = lambda n: (n-common-SMOOTH*C)/(NARROW*C)
    need = {'real': n_of(SECONDS), 'planted': n_of(PC_BAR)}
    print(f'C = {C}; e = (n* - {common} - {SMOOTH*C}) / {NARROW*C}; an arm\'s loss = mean of its last {WINDOW} readings, the reference read the same way; readable if the cut lies at n >= {need["real"]:.0f} (real) or {need["planted"]:.0f} (planted) on every seed')
    YARD = (('dev-A loss', 1), ('probe loss', 3))
    level = lambda r, col: float(np.mean([q[col] for q in r['readings']])) if r.get('readings') and len(r['readings']) == WINDOW else math.nan
    for b in ('real', 'planted'):
        for p in POINTS:
            refs = {r['seed']: r for r in by(kind='reference', bed=b, point=p)}; use = None; fits = {}
            for name, col in YARD:
                f = {s: cut_fit(r['curve'], col) for s, r in refs.items()}; cut = {s: (v[0][-1] if v else None) for s, v in f.items()}
                ok = len(refs) == len(SEEDS[b]) and all(v is not None and v >= need[b] for v in cut.values())
                out['yardstick'][f'{b} {p} {name}'] = {'cut_at': cut, 'readable': ok}; fits[name] = f
                if ok and use is None:
                    use = name
            out['yardstick'][f'{b} {p}'] = use or 'unreadable'
            print(f'{b}, {int(p*100)}%: yardstick {use or "UNREADABLE"} (' + '; '.join(f'{name}: cut at {out["yardstick"][f"{b} {p} {name}"]["cut_at"]}' for name, _ in YARD) + ')')
            for name, col in YARD:
                if not out['yardstick'][f'{b} {p} {name}']['readable']:
                    continue
                for r in by(kind='arm', bed=b, point=p)+by(kind='duplicate', bed=b, point=p):
                    n, how = crossing(*fits[name][r['seed']], level(r, col)); ref = refs[r['seed']]['curve']
                    out['e'].append({'bed': b, 'point': p, 'yardstick': name, 'marked': name == use, 'seed': r['seed'], 'grouping': r.get('grouping', 'duplicate'), 'move': r.get('move'), 'n_star': n, 'how': how, 'e': e_of(n),
                                     'arm_dev_acc': float(np.mean([q[2] for q in r['readings']])) if r.get('readings') else None, 'reference_dev_acc_at_n_star': float(np.interp(n, [c[0] for c in ref], [c[2] for c in ref])), 'alpha_ones': r.get('alpha_ones')})
    zero = {(x['bed'], x['point'], x['yardstick'], x['seed']): {'e': x['e'], 'how': x['how']} for x in out['e'] if x['grouping'] == 'random' and x['move'] == 0.}   # copies, taken before any change
    for x in out['e']:                                          # the marked reading: e minus the move-0 arm's e on the same seed and point (with common random numbers the move-0 arm is the reference)
        z = zero.get((x['bed'], x['point'], x['yardstick'], x['seed'])); x['e_unpaired'] = x['e']
        if z is None or z['how'] != 'exact':
            x['e'], x['how'] = math.nan, 'no zero point'        # an inexact zero point makes the cell unreadable
        else:
            x['e'] = x['e']-z['e']
    for x in out['e']:                                          # regression check of the pairing
        z = zero.get((x['bed'], x['point'], x['yardstick'], x['seed']))
        if z and z['how'] == 'exact' and not abs(x['e']-(x['e_unpaired']-z['e'])) <= 1e-12:
            raise SystemExit('pairing error')
    E = {}
    for x in out['e']:
        E.setdefault((x['bed'], x['point'], x['yardstick'], x['grouping'], x['move']), []).append(x)
    for (b, p, name, gname, m), xs in E.items():
        if gname == 'duplicate' or m == 0. or len(xs) != len(SEEDS[b]):
            continue
        v = out['best'].setdefault(f'{b} {p} {name} {gname}', {'per_move': {}, 'seeds': {}}); v['per_move'][m] = median_b([(x['e'], x['how'] == 'exact') for x in xs]); v['seeds'][m] = sorted((x['seed'], round(x['e'], 4), x['how']) for x in xs)
    for v in out['best'].values():
        m = max(v['per_move'], key=lambda q: (v['per_move'][q][0] if math.isfinite(v['per_move'][q][0]) else -math.inf, -q)); v['move'] = m; v['e'] = v['per_move'][m]; v['edge'] = 'top' if m == max(MOVES) else ('bottom' if m == min(MOVES) else None)

    def star(b, p, gname):
        v = out['best'].get(f'{b} {p} {out["yardstick"].get(f"{b} {p}")} {gname}'); return tuple(v['e']) if v else None
    readable = [p for p in POINTS if star('real', p, 'coupling') is not None]
    same = []                                                   # rate-0 check: the move-0 arm equals the reference exactly (code check of the common random numbers)
    for r in by(kind='arm', move=0.):
        ref = {c[0]: c for c in by(kind='reference', bed=r['bed'], seed=r['seed'], point=r['point'])[0]['curve']}; n0 = SMOOTH*r['C']
        ok = r['alpha_ones'] == 0 and len(r.get('readings', [])) == WINDOW and all(all(abs(q[j]-ref[n0+q[0]][j]) <= EQUAL*max(1., abs(ref[n0+q[0]][j])) for j in (1, 2, 3)) for q in r['readings'])
        same.append(ok)
    null = len(same) == 2*(nr+npl) and all(same)
    for p in readable:
        name = out['yardstick'][f'real {p}']; nl = E.get(('real', p, name, 'random', 0.), []); dp = E.get(('real', p, name, 'duplicate', None), [])
        out['controls'][f'zero point {p} (unpaired e of the move-0 arm)'] = {x['seed']: x['e_unpaired'] for x in nl}
        out['controls'][f'duplicates {p} (paired)'] = {'e': {x['seed']: x['e'] for x in dp}, 'sd': float(np.std([x['e'] for x in dp], ddof=1)) if len(dp) > 1 else math.nan}
    sdp = {p: out['controls'][f'duplicates {p} (paired)']['sd'] for p in readable}; medp = {p: float(np.median(list(out['controls'][f'duplicates {p} (paired)']['e'].values()))) for p in readable}
    sd_noise = max(sdp.values()) if sdp else math.nan
    noise_ok = bool(sdp) and all(v <= NOISE_GATE for v in sdp.values())          # RULES 9: per point, sample sd of the 6 paired duplicates <= .075 for a WORKS to be read
    fails_ok = bool(sdp) and all(v <= .11 for v in sdp.values())               # RULES 9: a FAILS is read only if sd <= .11 at every readable point
    bias_ok = bool(medp) and all(abs(v) <= .05 for v in medp.values())        # RULES 9: no bias in the yardstick: |median paired e of the duplicates| <= .05 at every readable point
    pc1 = {p: (at_least(max(star('planted', p, 'coupling'), star('planted', p, 'similar')), PC_BAR) if star('planted', p, 'coupling') and star('planted', p, 'similar') else False) for p in POINTS}
    pc2 = {p: (beats(star('planted', p, 'coupling'), star('planted', p, 'random')) if star('planted', p, 'coupling') and star('planted', p, 'random') else False) for p in POINTS}
    PC1, PC2 = all(v is True for v in pc1.values()), all(v is True for v in pc2.values())
    gates = [r for r in rows if r['kind'] == 'gate' and r['g'] == g]; gate_ok = judge_gate(rows, g)['fair'] if gates else None
    out['controls'] |= {'PC1 planted, sees e >= .22 at both points': pc1, 'PC2 planted, sees a better grouping': pc2, 'rate-0 check (move-0 arms equal the reference exactly)': {'arms': len(same), 'passes': null},
                        'noise gate per point (sd of 6 paired duplicates <= .075 for a WORKS, <= .11 for a FAILS)': {'sd': sdp, 'works readable': noise_ok, 'fails readable': fails_ok},
                        'bias test (|median paired duplicate e| <= .05)': {'median': medp, 'passes': bias_ok}, 'void gate (rows given, passed)': gate_ok,
                        'planted credit factor kappa (best planted e*)': {p: max(star('planted', p, gn)[0] for gn in GROUPINGS) if star('planted', p, 'coupling') else None for p in POINTS}}
    alive = {p: [at_least(star('real', p, gn), KILL) for gn in GROUPINGS] for p in readable}
    if not complete:
        m1 = m2 = 'INCOMPLETE'
    elif gate_ok is not True:
        m1 = m2 = 'UNCLEAR (void gate not passed or not given)'
    elif not (PC1 and null and readable and bias_ok):
        m1 = 'UNCLEAR'
    elif any(True in alive[p] for p in readable):
        m1 = 'WORKS' if noise_ok else 'UNCLEAR (noise gate: a WORKS cannot be read)'
    elif len(readable) == len(POINTS) and all(all(a is False for a in alive[p]) for p in readable):
        m1 = 'FAILS' if fails_ok else 'UNCLEAR (noise gate: a FAILS cannot be read)'
    else:
        m1 = 'UNCLEAR'
    beat = {p: beats(star('real', p, 'coupling'), star('real', p, 'random')) for p in readable}
    resolved = {p: abs(star('real', p, 'coupling')[0]-RATIO*max(star('real', p, 'random')[0], 0.)) >= 2*.723*sdp[p] for p in readable}   # RULES 9: Mark 2 is read only beyond 2 sd of a difference of two medians of 6
    beat = {p: (beat[p] if resolved[p] else None) for p in readable}; out['controls']['Mark 2 resolved per point'] = resolved
    if m1 in ('INCOMPLETE', 'UNCLEAR (void gate not passed or not given)'):
        pass
    elif m1 == 'FAILS':
        m2 = 'FAILS'
    elif m1 != 'WORKS' or not PC2:
        m2 = 'UNCLEAR'
    elif any(beat[p] is True and at_least(star('real', p, 'coupling'), KILL) is True for p in readable):
        m2 = 'WORKS'
    elif len(readable) == len(POINTS) and all(beat[p] is False for p in readable):
        m2 = 'FAILS'
    else:
        m2 = 'UNCLEAR'
    for p in readable:
        top = max(GROUPINGS, key=lambda gn: star('real', p, gn)[0]); v = out['best'][f'real {p} {out["yardstick"][f"real {p}"]} {top}']
        xs = E.get(('real', p, out['yardstick'][f'real {p}'], top, v['move']), []); unp = float(np.median([x['e_unpaired'] for x in xs])) if xs else math.nan
        out['notes'].append(f'real {int(p*100)}%: best cell {top} at move {v["move"]:g}, paired e* {v["e"][0]:.3f} ({"exact" if v["e"][1] else "lower bound"}), unpaired median {unp:.3f}, seeds {v["seeds"][v["move"]]}, alpha ones {sorted(x["alpha_ones"] for x in xs)}' + (f'; the best move lies at the {v["edge"]} edge of the grid' if v['edge'] else ''))
    kap = [v for v in out['controls']['planted credit factor kappa (best planted e*)'].values() if v is not None]
    if m1 == 'FAILS':
        out['notes'].append(f'FAILS words (RULES 9): kills Design A with groups of 16 on this bed' + (f' (this build: planted credit kappa {min(kap):.2f} < .5)' if kap and min(kap) < .5 else '') + '; groups of 4 on a bed where the quarter-width copy falls short stay untested')
    out['marks'] = {'design (Mark 1)': m1, 'coupling (Mark 2)': m2, 'one GPU seconds, e* >= .26 (reported only)': {p: max(star('real', p, gn)[0] for gn in GROUPINGS) >= SECONDS for p in readable}}
    print('\nbest move per grouping, median over seeds (marked yardstick):')
    for k, v in out['best'].items():
        if k.split()[2] + ' loss' == out['yardstick'].get(' '.join(k.split()[:2])) or ' '.join(k.split()[2:4]) == out['yardstick'].get(' '.join(k.split()[:2])):
            print(f'  {k}: e* {v["e"][0]:.3f}{"" if v["e"][1] else " (lower bound)"} at move {v["move"]:g}; per move ' + ', '.join(f'{q:g}: {x[0]:.3f}{"" if x[1] else "+"}' for q, x in sorted(v['per_move'].items())))
    print('controls:', json.dumps(out['controls'], default=str)); print('notes:'); [print('  '+n) for n in out['notes']]
    print('MARKS:', json.dumps(out['marks'], default=str)); print(f'VERDICT: groups of {g}: design {m1}, coupling {m2}')
    json.dump(out, open(Path(paths[0]).with_name('judge.json'), 'w'), indent=1, default=str); return 0


def check_small() -> int:
    torch.set_default_dtype(torch.float64); cfg = Config(g=16, width=64, w_or=40., work=8., common=128, n_max=320, every=16, probe=512, coupling_times=1, or_budget=100, gate_epochs=1, alpha_images=128)
    images = data.made_up((6000, 500, 500), dtype=torch.float64); d = data.features(images, 1, cfg.shape.width); ok = True
    for g in (4, 16, 32):
        cfg.g = g; c = checks(d, cfg, 1e-9); print(g, json.dumps(c)); ok &= c['passed']
    cfg.g = 16; t = trainer(d, 5, cfg); big, true = planted_start(cfg.shape, 16, 5, 'cpu', torch.float64); t.w.flat.copy_(big.flat)
    while t.meter.u < 3:
        t.ordinary()
    rec = {k: recovered(groups_of(k, t, cfg, 5, .2)[0], true) for k in GROUPINGS}; print('planted groups recovered:', rec)
    rows = {'dev': torch.arange(d.sizes[0], d.sizes[0]+d.sizes[1]), 'probe': torch.arange(512)}; snap = snapshot(t); lev = Levels(cfg.shape, true)
    ref = reference(t, snap, cfg, rows); arm = v_arm(t, snap, lev, 2.5e-4, cfg, rows, 5, .2); null = v_arm(t, snap, lev, 0., cfg, rows, 5, .2); dup = duplicate(t, snap, cfg, rows, 5, .2)
    n_end = SMOOTH*null['C']+cfg.common; refn = {c[0]: c[3] for c in ref['curve']}
    exact = all(abs(q[3]-refn[SMOOTH*null['C']+q[0]]) == 0 for q in null['readings'])
    print('C', arm['C'], 'arm alpha ones', arm['alpha_ones'], 'null alpha ones', null['alpha_ones'], 'null readings equal the reference (common random numbers):', exact, 'n_end', n_end, 'duplicate readings', len(dup['readings']))
    ok &= rec['similar'] == 1. and null['alpha_ones'] == 0 and exact and len(arm['readings']) == WINDOW and len(dup['readings']) == WINDOW
    print('CHECK', 'PASSED' if ok else 'FAILED'); return 0 if ok else 4


def main(argc: int, *argv: str) -> int:
    if argc >= 2 and argv[1] == 'check':
        return check_small()
    if argc in (4, 6, 7) and argv[1] == 'gate':                 # gate G ROWS [RATES EPOCHS [SEEDS]]: stage 0, or a registered extension
        return gate(int(argv[2]), argv[3], rates=tuple(map(float, argv[4].split(','))) if argc > 4 else GATE_RATES, epochs=int(argv[5]) if argc > 5 else GATE_EPOCHS, seeds=tuple(map(int, argv[6].split(','))) if argc > 6 else None)
    if argc == 6 and argv[1] == 'run':
        return run(int(argv[2]), argv[3], tuple(map(int, argv[4].split(','))), tuple(map(int, argv[5].split(','))) if argv[5] != '-' else ())
    if argc == 3 and argv[1] == 'dryrun':
        gate(16, argv[2], dry=True); return run(16, argv[2], SEEDS['real'], SEEDS['planted'], dry=True)
    if argc >= 3 and argv[1] == 'judge':
        return judge(list(argv[2:]))
    print(__doc__); return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
