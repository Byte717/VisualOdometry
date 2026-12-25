"""X27: kill test of Design A of the X11 follow-ups ("real levels": a narrow copy of the X11 network, trained in V-cycles), by RULES.md in this folder.
usage:
  python x27.py check            self-checks at width 32 in 64 bits on made-up images, CPU (no real image is read)
  python x27.py run ROWS.jsonl   the one run (iLab, one GPU, through code/ra/gpu.sbatch): full-width self-checks, void check, planted bed, real bed; one JSON row per item, flushed at once
  python x27.py dryrun ROWS.jsonl the same path on the CPU at width 32 with made-up images (tests the program and the judge only)
  python x27.py judge ROWS.jsonl e of every arm, the controls and the marks, from the rows alone (CPU, no torch needed beyond import)
The X11 modules are imported from ./x11 (a copy of research_autonomy/code/x11; their sha256 are printed). Numbers: u = one ordinary step of 512 images (X11, SPEC section 1)."""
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
X11 = HERE/'x11' if (HERE/'x11').is_dir() else HERE.parent.parent/'code'/'x11'    # iLab: a copy beside this file; repository: research_autonomy/code/x11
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
RATE, BATCH, OR_BUDGET = 2.5e-4, 128, 3900          # X11's most accurate and fastest ordinary setting (stage2_results/target.1.json); output biases train in the first 2% of 3,900 u, as in its runs
W_OR, T_A = 7122.666666666675/5, .90825             # median work of that setting to the target, and the target on dev-A (target.1.json)
POINTS = (.2, .5)                                   # save points, shares of W_OR
SEEDS = {'planted': (201, 202, 203), 'real': (1, 2, 3)}
WORK, COMMON, NARROW, SMOOTH, GAMMA = 300., 200, 32, 4, .125
RATES_N = (2.5e-4, 1e-3, 4e-3)                      # narrow learning rates
GROUPINGS = ('coupling', 'random', 'similar')
EVERY, N_MAX, PROBE = 16, 6000, 8192                # ordinary reference: scored every 16 steps up to 6,000 steps; probe of training images for the second yardstick
VOID_RATES, TAUS, VOID_SCORES = (2.5e-4, 5e-4, 1e-3), (30, 100, 300), 200
KILL, SECONDS, PLANT_MIN, RATIO, NULL_TOL, BREAK_EVEN = .11, .26, .5, 1.1, .05, .1228
PINNED = {'cost.py': '096785f1d78245f2991e277ccd800537112e6c3416f4bbb1d1d56cc7b901a15c', 'coupling.py': '4a08afc17b9df314dd68743730e33ec499fc02cac3def555b6e25d22522cc591', 'data.py': '4ecd08696aadb28fe392df0b411cdcaa4e3629e3ac3f8958691d7edd9a261bcc',
          'engine.py': '8c6701dc5daf640f512a4547c989456e14b0f68fffa908a0734d1d642421e77b', 'grouping.py': '922f127aea9a7abda4c3665f7340338b7c502db3080ef3ebae84b749602de02e', 'leaders.py': '9d6f59d9d5cfe5c8434e7655554c154adc5d2e5af34e06ce1e7c645004afdeb6',
          'local.py': '161b56282719f106231fdf753ef76a931bd3ba4bf7ef6a5bac6fdf840f1effe7', 'net.py': '6ba0ad3473f7f4e37dd2d90ae7a5bd7631d11841f5a1286d62ccf60b613dae84', 'team.py': '4cd865700929ee3c28d5f60a8a4e8c080c74d6212db4ca3d095e6b11c2f832f1'}   # research_autonomy/code/x11 as committed


class Config:
    """Sizes; the real run uses the defaults, the CPU check a small copy."""
    def __init__(self, width=1568, w_or=W_OR, work=WORK, common=COMMON, n_max=N_MAX, every=EVERY, probe=PROBE, coupling_times=4, void_share=1., or_budget=OR_BUDGET):
        self.shape, self.or_budget = Shape(width=width), or_budget; self.w_or, self.work, self.common, self.n_max, self.every, self.probe = w_or, work, common, n_max, every, probe
        self.coupling_times, self.void_share = coupling_times, void_share


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- the two levels: groups of 4 units per layer and the maps between the big net and its narrow copy (later_levels.md section 3)

class Levels:
    def __init__(self, shape: Shape, groups: list):
        self.shape, self.k = shape, shape.width//4
        self.order = [g.flatten() for g in groups]; self.inv = [torch.argsort(o) for o in self.order]
        for o in self.order:
            if not torch.equal(torch.sort(o).values, torch.arange(shape.width, device=o.device)):
                raise ValueError('groups must cover every unit of a layer once')

    def restrict(self, w: Weights) -> list:
        """R: narrow weight from group b to group a = mean over receivers in a of the sum over senders in b; biases averaged; output weights summed over senders."""
        k, o, L = self.k, self.order, self.shape.layers
        Z = [w.W[0][o[0]].view(k, 4, -1).mean(1), w.b[0][o[0]].view(k, 4).mean(1)]
        for l in range(1, L):
            Z += [w.W[l][o[l]][:, o[l-1]].view(k, 4, k, 4).sum(3).mean(1), w.b[l][o[l]].view(k, 4).mean(1)]
        return Z+[w.U[o[L-1]].view(k, 4, -1).sum(1)]

    def prolong(self, dZ: list) -> Weights:
        """P: a narrow change dZ[a,b] goes to every W[i,j], i in a, j in b, divided by the size of the sender group (4; 1 for the fixed input features). R P = identity."""
        shape, inv, L = self.shape, self.inv, self.shape.layers
        d = Weights(shape, torch.zeros(shape.size, dtype=dZ[0].dtype, device=dZ[0].device))
        d.W[0] = dZ[0].repeat_interleave(4, 0)[inv[0]]; d.b[0] = dZ[1].repeat_interleave(4)[inv[0]]
        for l in range(1, L):
            d.W[l] = (dZ[2*l]/4).repeat_interleave(4, 0).repeat_interleave(4, 1)[inv[l]][:, inv[l-1]]; d.b[l] = dZ[2*l+1].repeat_interleave(4)[inv[l]]
        d.U.copy_((dZ[-1]/4).repeat_interleave(4, 0)[inv[L-1]]); return d

    def adjoint(self, g: list) -> list:
        """P^T of a big gradient in the order of Weights.rows (W0, b0, ..., U): <P dz, g> = <dz, P^T g>."""
        k, o, L = self.k, self.order, self.shape.layers
        out = [g[0][o[0]].view(k, 4, -1).sum(1), g[1][o[0]].view(k, 4).sum(1)]
        for l in range(1, L):
            out += [g[2*l][o[l]][:, o[l-1]].view(k, 4, k, 4).sum((1, 3))/4, g[2*l+1][o[l]].view(k, 4).sum(1)]
        return out+[g[-1][o[L-1]].view(k, 4, -1).sum(1)/4]


QUARTER, WHOLE = (0, 1, 3, 5, 7), (2, 4, 6, 8)                   # narrow tensors [Z0, zb0, Z1, zb1, Z2, zb2, Z3, zb3, ZU]: first layer and biases; inner and output weights


def narrow_out(Z: list, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    h = torch.addmm(Z[1], x, Z[0].T).relu()
    for l in range(1, len(Z)//2):
        h = torch.addmm(Z[2*l+1], h, Z[2*l].T).relu()
    return torch.addmm(c, h, Z[-1])


def narrow_madds(shape: Shape) -> int:
    """One image through a narrow step, counted as cost.step counts a big one: forward, signal from the outputs down to the input of the second layer, weight gradients."""
    n, k, C, L = shape.width, shape.width//4, shape.outputs, shape.layers; fwd = n*k+(L-1)*k*k+k*C
    return fwd+k*C+(L-1)*k*k+fwd


class Costs:
    def __init__(self, shape: Shape, batch: int = BATCH):
        unit = 512*cost.step(shape, everything(shape)); self.unit = unit
        self.big = batch*cost.step(shape, everything(shape))/unit; self.narrow = batch*narrow_madds(shape)/unit
        self.forward = batch*cost.forward(shape)/unit; self.maps = 2*shape.size/unit                   # R and P: one add per weight each
        self.cycle = SMOOTH*self.big+(NARROW+1)*self.narrow+2*self.forward+self.maps                    # 4 big steps; 32 narrow steps and the narrow gradient of tau; alpha: 2 forward passes


# ---- groups

def match(A: torch.Tensor, g: torch.Generator) -> list:
    """Heavy-edge matching: units in a random order, units without any coupling (dead: a row of zeros) after all others, as X11 lets them fill up groups at random;
    each free unit is paired with its free partner of largest affinity (exact ties broken at random)."""
    m = len(A); A = A.double().cpu().clone(); dead = (A.fill_diagonal_(0) == 0).all(1); A = A+1e-12*torch.rand(m, m, generator=g, dtype=torch.float64); A = (A+A.T)/2; A.fill_diagonal_(-math.inf)
    free = torch.ones(m, dtype=torch.bool); pairs = []; order = torch.randperm(m, generator=g)
    for i in torch.cat([order[~dead[order]], order[dead[order]]]).tolist():
        if not free[i]:
            continue
        free[i] = False; j = int(A[i].masked_fill(~free, -math.inf).argmax()); free[j] = False; pairs.append((i, j))
    return pairs


def quads(A: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Pair twice, as in aggregation multigrid: units into pairs, pairs into groups of 4 (affinity of two pairs = sum of the 4 cross affinities)."""
    A = A.double().cpu().clone(); A.fill_diagonal_(0); p = torch.tensor(match(A, g)); f = p.flatten()
    A2 = A[f][:, f].view(len(p), 2, len(p), 2).sum((1, 3)); pp = torch.tensor(match(A2, g))
    return torch.cat([p[pp[:, 0]], p[pp[:, 1]]], 1)


def similar(w: Weights) -> list:
    """Cosine of [incoming row, bias, outgoing column] between the units of one layer (similar-weight groups, as in later_levels.md [1])."""
    L, out = w.shape.layers, []
    for l in range(L):
        v = torch.cat([w.W[l], w.b[l][:, None], (w.W[l+1].T if l < L-1 else w.U)], 1).double(); u = v/v.norm(dim=1, keepdim=True).clamp_min(1e-300)
        out.append((u@u.T).fill_diagonal_(0))
    return out


def groups_of(kind: str, t: Trainer, cfg: Config, seed: int, point: float) -> tuple[list, float]:
    """Groups of every layer (k x 4 unit numbers, on the device) and the counted work of finding them, in u."""
    shape, n, L, dev = t.shape, t.shape.width, t.shape.layers, t.w.flat.device; g = rng(seed, f'x27 {kind} groups {point}')
    if kind == 'random':
        return [torch.randperm(n, generator=g).view(-1, 4).to(dev) for _ in range(L)], 0.
    if kind == 'similar':
        return [quads(A, g).to(dev) for A in similar(t.w)], L*n*(n+1+n)*(n+1)/Costs(shape).unit    # vectors and their products, about
    meter = Meter(shape, 1); size = coupling.SIZES['block'].times(cfg.coupling_times)
    q = coupling.measure('block', size, t.w, t.w, t.data, rng(seed, f'x27 coupling {point}'), InTurn(meter)).q
    return [quads(q[l*n:(l+1)*n, l*n:(l+1)*n], g).to(dev) for l in range(L)], meter.u


def recovered(found: list, true: list) -> float:
    """Share of found groups that equal a true group as sets."""
    hit = tot = 0
    for f, t in zip(found, true):
        truth = {tuple(sorted(r)) for r in t.tolist()}; hit += sum(tuple(sorted(r)) in truth for r in f.tolist()); tot += len(f)
    return hit/tot


# ---- ordinary training (X11's own Trainer), snapshots, scoring

def trainer(d: data.Data, seed: int, cfg: Config) -> Trainer:
    return Trainer(Setting('OR', seed, RATE, cfg.or_budget, batch=BATCH), d, cfg.shape)


def snapshot(t: Trainer) -> dict:
    return {'w': t.w.flat.clone(), 'm': t.m.flat.clone(), 'v': t.v.flat.clone(), 'done': t.done, 'draw': t.stream.draw.get_state(), 'waiting': t.stream.waiting.clone(), 'madds': Counter(t.meter.madds)}


def restore(t: Trainer, s: dict) -> None:
    t.w.flat.copy_(s['w']); t.m.flat.copy_(s['m']); t.v.flat.copy_(s['v']); t.done = s['done']; t.stream.draw.set_state(s['draw']); t.stream.waiting = s['waiting'].clone(); t.meter.madds = Counter(s['madds'])


def big_step(t: Trainer) -> tuple:
    """One ordinary step exactly as Trainer.ordinary (checked bit for bit), also returning its images and gradient."""
    images = t.stream.take(1, t.s.batch)[0]; t.done += 1; span = everything(t.shape); bias = t.bias
    g = gradients(t.w, t.data.x[images], t.data.t[images], span, bias=bias); kept = [x.clone() for x in g]
    adam(t.w.rows(span, bias), g, t.m.rows(span, bias), t.v.rows(span, bias), t.done, rate_at(t.s.rate, t.done))
    t.meter.work('steps', len(images)*cost.step(t.shape, span)); return images, kept


@torch.no_grad()
def scores(out, d: data.Data, rows: torch.Tensor) -> tuple[float, float]:
    """Mean cross-entropy and accuracy over rows; out(x) gives the logits."""
    total, right = 0., 0
    for r in rows.split(4096):
        o = out(d.x[r]); total += float(loss(o, d.t[r], Shape()))*len(r); right += int((o.argmax(1) == d.t[r].argmax(1)).sum())
    return total/len(rows), right/len(rows)


def big_scores(t: Trainer, rows):
    return scores(lambda x: forward(t.w, x)[1], t.data, rows)


# ---- one V-cycle arm and the ordinary reference

def v_arm(t: Trainer, snap: dict, lev: Levels, rate_n: float, cfg: Config, rows: dict) -> dict:
    """From a save point: cycles (down, 32 narrow steps with the coherence term, join with alpha in {0, 1}, 4 ordinary steps) while the counted work stays within cfg.work; then cfg.common ordinary steps."""
    restore(t, snap); shape, x, y = t.shape, t.data.x, t.data.t; K = Costs(shape); c = t.w.c
    if t.bias:
        raise RuntimeError('the output biases must be fixed at a save point')
    Zm = Zv = None; steps = 0; used = 0.; C = 0; alphas = 0; last = None; start = time.perf_counter()
    while used+K.cycle+(K.big if last is None else 0.) <= cfg.work+1e-9:
        if last is None:                                            # first cycle: a big gradient of its own for tau, counted
            images = t.stream.take(1, BATCH)[0]; last = (images, [g.clone() for g in gradients(t.w, x[images], y[images], everything(shape))]); used += K.big
        z0 = lev.restrict(t.w); Z = [z.clone().requires_grad_() for z in z0]
        if Zm is None:
            Zm, Zv = [torch.zeros_like(z) for z in z0], [torch.zeros_like(z) for z in z0]
        images, g = last
        tau = [a-b for a, b in zip(torch.autograd.grad(loss(narrow_out(Z, x[images], c), y[images], shape), Z), lev.adjoint(g))]
        for _ in range(NARROW):
            images = t.stream.take(1, BATCH)[0]
            obj = loss(narrow_out(Z, x[images], c), y[images], shape)-GAMMA*sum((a*z).sum() for a, z in zip(tau, Z))
            gz = list(torch.autograd.grad(obj, Z)); steps += 1
            if not all(x.is_contiguous() for x in gz):
                raise RuntimeError('a narrow gradient is not contiguous')
            with torch.no_grad():                                   # P passes first-layer weights and biases on undivided, inner and output weights divided by 4:
                for part, r in ((QUARTER, rate_n/4), (WHOLE, rate_n)):  # so rate_n/4 on the first and rate_n on the second moves every big weight alike (rate_n = 1e-3: like one ordinary step)
                    adam([Z[i].detach() for i in part], [gz[i] for i in part], [Zm[i] for i in part], [Zv[i] for i in part], steps, rate_at(r, steps))
        delta = lev.prolong([z.detach()-z_ for z, z_ in zip(Z, z0)]); images = t.stream.take(1, BATCH)[0]
        with torch.no_grad():
            L0 = float(loss(forward(t.w, x[images])[1], y[images], shape)); L1 = float(loss(forward(Weights(shape, t.w.flat+delta.flat), x[images])[1], y[images], shape))
            if L1 < L0:
                t.w.flat.add_(delta.flat); alphas += 1
        for _ in range(SMOOTH):
            last = big_step(t)
        used += K.cycle; C += 1
    after = big_scores(t, rows['dev'])
    for _ in range(cfg.common):
        big_step(t)
    dev, probe = big_scores(t, rows['dev']), big_scores(t, rows['probe'])
    return {'C': C, 'common': cfg.common, 'work_u': used, 'alpha_ones': alphas, 'narrow_steps': steps, 'big_steps': SMOOTH*C+cfg.common, 'dev_loss_after_cycles': after[0], 'dev_acc_after_cycles': after[1],
            'dev_loss': dev[0], 'dev_acc': dev[1], 'probe_loss': probe[0], 'seconds': time.perf_counter()-start}


def reference(t: Trainer, snap: dict, cfg: Config, rows: dict) -> dict:
    """Ordinary training from the save point (X11's Trainer.ordinary), scored every cfg.every steps: dev-A loss, dev-A accuracy, probe loss."""
    restore(t, snap); out = []; start = time.perf_counter()
    for n in range(cfg.n_max+1):
        if n % cfg.every == 0:
            dev, probe = big_scores(t, rows['dev']), big_scores(t, rows['probe']); out.append([n, dev[0], dev[1], probe[0]])
        if n < cfg.n_max:
            t.ordinary()
    return {'curve': out, 'seconds': time.perf_counter()-start}


# ---- the planted bed: a narrow net copied four times (levels must help there)

def planted_start(shape: Shape, seed: int, device, dtype) -> tuple[Weights, list]:
    """Narrow weights with He initialisation for their own inputs; every narrow unit becomes 4 identical units at random places; returns the big weights and the true groups."""
    n, k, L, C = shape.width, shape.width//4, shape.layers, shape.outputs; g = rng(seed, 'x27 planted start')
    Z = [torch.randn(k, n, generator=g, dtype=torch.float64)*math.sqrt(2/n), torch.zeros(k, dtype=torch.float64)]
    for _ in range(1, L):
        Z += [torch.randn(k, k, generator=g, dtype=torch.float64)*math.sqrt(2/k), torch.zeros(k, dtype=torch.float64)]
    Z += [torch.randn(k, C, generator=g, dtype=torch.float64)*math.sqrt(2/k)]
    true = [torch.randperm(n, generator=g).view(k, 4).to(device) for _ in range(L)]
    big = Levels(shape, true).prolong([z.to(device, dtype) for z in Z]); return big, true


# ---- the void check: the narrow net (width/4) alone, from its own start

def void_run(d: data.Data, seed: int, rate: float, cfg: Config, rows: dict) -> dict:
    shape = cfg.shape; n, k, L, C = shape.width, shape.width//4, shape.layers, shape.outputs; dev = d.x.device; K = Costs(shape); g = rng(seed, 'x27 void start')
    Z = [torch.randn(k, n, generator=g, dtype=torch.float64)*math.sqrt(2/n), torch.zeros(k, dtype=torch.float64)]
    for _ in range(1, L):
        Z += [torch.randn(k, k, generator=g, dtype=torch.float64)*math.sqrt(2/k), torch.zeros(k, dtype=torch.float64)]
    Z = [z.to(dev, d.x.dtype).requires_grad_() for z in Z+[torch.randn(k, C, generator=g, dtype=torch.float64)*math.sqrt(2/k)]]
    c = torch.zeros(C, dtype=d.x.dtype, device=dev, requires_grad=True); stream = data.Stream(seed, d.sizes[0], dev)
    budget = cfg.void_share*cfg.w_or; steps = int(budget/K.narrow); every = max(1, steps//VOID_SCORES); m = [torch.zeros_like(z) for z in Z+[c]]; v = [torch.zeros_like(z) for z in Z+[c]]
    ema = {tau: [z.detach().clone() for z in Z] for tau in TAUS}; curve = []; last_u = 0.; started = False; start = time.perf_counter()
    for s in range(1, steps+1):
        images = stream.take(1, BATCH)[0]; u = (s-1)*K.narrow; params = Z+([c] if u < .02*budget else [])
        grads = list(torch.autograd.grad(loss(narrow_out(Z, d.x[images], c), d.t[images], shape), params))
        with torch.no_grad():
            adam([p.detach() for p in params], grads, m[:len(params)], v[:len(params)], s, rate_at(rate, s))
        if s % every == 0 or s == steps:
            u = s*K.narrow; row = [u]
            with torch.no_grad():
                for tau in TAUS:
                    a = 1-math.exp(-(u-last_u)/tau) if started else 1.          # as X11: the averages start as a copy at the first scoring at or after 32 u
                    for e, z in zip(ema[tau], Z):
                        e.add_(a*(z.detach()-e))
                    row.append(scores(lambda xx: narrow_out(ema[tau], xx, c.detach()), d, rows['dev'])[1])
            curve.append(row); last_u = u; started = started or u >= 32
    return {'curve': curve, 'steps': steps, 'seconds': time.perf_counter()-start}


# ---- checks (a failed one stops the run)

def checks(d: data.Data, cfg: Config, tol: float, bits: float = 0.) -> dict:
    shape, dev, dt = cfg.shape, d.x.device, d.x.dtype; out = {}; g = rng(7, 'x27 check'); k = shape.width//4
    groups = [torch.randperm(shape.width, generator=g).view(k, 4).to(dev) for _ in range(shape.layers)]; lev = Levels(shape, groups)
    dZ = [torch.randn(z.shape, generator=g, dtype=torch.float64).to(dev, dt) for z in lev.restrict(Weights(shape, torch.zeros(shape.size, device=dev, dtype=dt)))]
    back = lev.restrict(lev.prolong(dZ)); out['R P = I'] = max(float((a-b).abs().max()/b.abs().max()) for a, b in zip(back, dZ))
    G = [torch.randn(r.shape, generator=g, dtype=torch.float64).to(dev, dt) for r in Weights(shape, torch.zeros(shape.size, device=dev, dtype=dt)).rows(everything(shape))]
    P = lev.prolong(dZ).rows(everything(shape)); left = sum(float((a*b).sum()) for a, b in zip(P, G)); right = sum(float((a*b).sum()) for a, b in zip(dZ, lev.adjoint(G)))
    out['adjoint'] = abs(left-right)/sum(float((a*b).abs().sum()) for a, b in zip(P, G))
    big, true = planted_start(shape, 9, dev, dt); lt = Levels(shape, true); Z = lt.restrict(big); rows = torch.arange(256, device=dev)
    o1, o2 = forward(big, d.x[rows])[1], narrow_out(Z, d.x[rows], big.c); out['copy logits'] = float((o1-o2).abs().max()/o2.abs().max())
    gf = gradients(big, d.x[rows], d.t[rows], everything(shape)); Zg = [z.clone().requires_grad_() for z in Z]
    gc = torch.autograd.grad(loss(narrow_out(Zg, d.x[rows], big.c), d.t[rows], shape), Zg); out['tau on a copy'] = max(float((a-b).abs().max()/a.abs().max().clamp_min(1e-30)) for a, b in zip(gc, lt.adjoint(gf)))
    t = trainer(d, 3, cfg)
    for _ in range(int(.02*cfg.or_budget/Costs(shape).big)+3):
        t.ordinary()
    s = snapshot(t); [t.ordinary() for _ in range(5)]; a = t.w.flat.clone(); restore(t, s); [big_step(t) for _ in range(5)]
    out['big step = ordinary (bits)'] = float((t.w.flat-a).abs().max()); restore(t, s); [t.ordinary() for _ in range(5)]; out['restore (bits)'] = float((t.w.flat-a).abs().max())
    bad = {k: v for k, v in out.items() if not (v <= (bits if 'bits' in k else tol))}
    out['passed'] = not bad; out['failed'] = sorted(bad); return out


# ---- the run

def emit(f, row: dict) -> None:
    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps({k: v for k, v in row.items() if k not in ('curve',)})[:400], flush=True)


def key(r: dict) -> tuple:
    return tuple(r.get(k) for k in ('kind', 'bed', 'seed', 'point', 'grouping', 'rate'))


def bed(f, kind: str, images: data.Images, cfg: Config, done: dict) -> None:
    """A job cut off by its time limit is continued by the same command: save points are trained again (the same numbers), items already in the rows are skipped."""
    for seed in SEEDS[kind]:
        d = data.features(images, seed, cfg.shape.width); t = trainer(d, seed, cfg); true = None
        if kind == 'planted':
            big, true = planted_start(cfg.shape, seed, d.x.device, d.x.dtype); t.w.flat.copy_(big.flat)
        rows = {'dev': torch.arange(d.sizes[0], d.sizes[0]+d.sizes[1], device=d.x.device), 'probe': torch.randperm(d.sizes[0], generator=rng(seed, 'x27 probe'))[:cfg.probe].to(d.x.device)}
        for point in POINTS:
            while t.meter.u < point*cfg.w_or:
                t.ordinary()
            snap = snapshot(t); u0 = t.meter.u; base = big_scores(t, rows['dev']); at = {'bed': kind, 'seed': seed, 'point': point}
            digest = hashlib.sha256(t.w.flat.detach().cpu().numpy().tobytes()).hexdigest(); old = done.get(('save', kind, seed, point, None, None))
            if old is None:
                emit(f, {'kind': 'save', **at, 'u': u0, 'updates': t.done, 'dev_loss': base[0], 'dev_acc': base[1], 'w_sha256': digest})
            elif old['w_sha256'] != digest or old['updates'] != t.done:
                raise SystemExit(f'continued run: the save point {at} differs from the one written before; stop')
            if ('reference', kind, seed, point, None, None) not in done:
                emit(f, {'kind': 'reference', **at, **reference(t, snap, cfg, rows)})
            for gname in GROUPINGS:
                todo = [r for r in RATES_N+((0.,) if (kind == 'real' and gname == 'random') else ()) if ('arm', kind, seed, point, gname, r) not in done]
                if not todo and ('groups', kind, seed, point, gname, None) in done:
                    continue
                restore(t, snap); grp, gu = groups_of(gname, t, cfg, seed, point); lev = Levels(cfg.shape, grp)
                if ('groups', kind, seed, point, gname, None) not in done:
                    emit(f, {'kind': 'groups', **at, 'grouping': gname, 'work_u': gu, 'recovered': recovered(grp, true) if true else None})
                for r in todo:
                    emit(f, {'kind': 'arm', **at, 'grouping': gname, 'rate': r, **v_arm(t, snap, lev, r, cfg, rows)})
            restore(t, snap)
        del t, d; torch.cuda.empty_cache() if torch.cuda.is_available() else None


def run(path: str, dry: bool = False) -> int:
    """dry: the same path on the CPU at width 32 with made-up images, for testing the program and the judge only."""
    if dry:
        torch.set_default_dtype(torch.float64); dev, cfg = 'cpu', Config(width=32, w_or=40., work=6., common=4, n_max=96, every=8, probe=512, coupling_times=1, void_share=.05, or_budget=100)
    else:
        dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; cfg = Config()
    files = {p.name: sha(p) for p in sorted(X11.glob('*.py'))}; files['x27.py'] = sha(HERE/'x27.py')
    done = {key(r): r for r in map(json.loads, filter(str.strip, open(path)))} if Path(path).exists() else {}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        if not dry and any(files.get(k) != v for k, v in PINNED.items()):
            print('X11 modules differ from the committed ones: stop', {k: files.get(k) for k in PINNED}); return 4
        emit(f, {'kind': 'start', 'dry': dry, 'when': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'gpu': 'cpu' if dry else torch.cuda.get_device_name(0), 'torch': torch.__version__, 'files': files, 'costs': vars(Costs(cfg.shape))})
        images = data.made_up((6000, 500, 500), dtype=torch.float64) if dry else data.fashion(dev)
        c = checks(data.features(images, 1, cfg.shape.width), cfg, 1e-9 if dry else 1e-4, 0. if dry else 1e-6); emit(f, {'kind': 'check', **c})
        if not c['passed']:
            print('CHECKS FAILED: stop'); return 4
        for kind in ('real', 'planted'):                                    # the question first, then its positive control, then the void check
            bed(f, kind, images, cfg, done)
        for seed in SEEDS['real']:
            d = data.features(images, seed, cfg.shape.width); rows = {'dev': torch.arange(d.sizes[0], d.sizes[0]+d.sizes[1], device=dev)}
            for r in VOID_RATES:
                if ('void', None, seed, None, None, r) not in done:
                    emit(f, {'kind': 'void', 'seed': seed, 'rate': r, **void_run(d, seed, r, cfg, rows)})
            del d
        emit(f, {'kind': 'end', 'when': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    return 0


# ---- judge: e, controls and marks from the rows alone (RULES.md sections 3 to 5)

def decreasing_fit(y: list) -> list:
    """Least-squares non-increasing fit (pool adjacent violators)."""
    blocks = []
    for v in y:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            a, b = blocks.pop(), blocks.pop(); blocks.append([(a[0]*a[1]+b[0]*b[1])/(a[1]+b[1]), a[1]+b[1]])
    return [v for v, k in blocks for _ in range(k)]


def cut_fit(curve: list, col: int) -> tuple | None:
    """The reference up to its lowest point (lowest centred running mean over 5 scorings, first if tied), and the non-increasing fit of that part. None if a value is not finite."""
    ns, y = [c[0] for c in curve], [c[col] for c in curve]
    if not all(map(math.isfinite, y)):
        return None
    m = [float(np.mean(y[max(0, i-2):i+3])) for i in range(len(y))]; i = min(range(len(m)), key=lambda j: (m[j], j))
    return ns[:i+1], decreasing_fit(y[:i+1])


def crossing(ns: list, fit: list, level: float) -> tuple[float, str]:
    """n* = first n at which the fit reaches the level, linear between scorings. 'exact'; 'lower bound' if the level is below the lowest fitted value
    (ordinary training never got there before its lowest point: n* > the cut, taken at the cut); 'not finite' counts as worse than the save point (n* = 0)."""
    if not math.isfinite(level):
        return 0., 'not finite'
    if level < fit[-1]:
        return float(ns[-1]), 'lower bound'
    i = next(i for i, v in enumerate(fit) if v <= level)
    if i == 0:
        return 0., 'exact'
    a, b = fit[i-1], fit[i]; return float(ns[i-1]+(ns[i]-ns[i-1])*(a-level)/(a-b)), 'exact'


def median3(cells: list) -> tuple[float, bool]:
    """Median of (e, exact) values; exact only if the middle value is exact and no lower bound lies below it."""
    s = sorted(cells, key=lambda c: c[0]); mid = s[len(s)//2]
    return mid[0], mid[1] and all(ex or v >= mid[0] for v, ex in cells)


def at_least(v: tuple, thr: float):
    """True value >= thr? True, False, or None (cannot be told: a lower bound below thr)."""
    return True if v[0] >= thr else (False if v[1] else None)


def beats(c: tuple, r: tuple):
    """True e(coupling) >= 1.1 x max(true e(random), 0)? True, False, or None."""
    thr = RATIO*max(r[0], 0.)
    if c[0] >= thr and r[1]:
        return True
    if c[0] < thr and c[1]:
        return False
    return None


def judge(path: str) -> int:
    rows = [json.loads(x) for x in open(path) if x.strip()]; by = lambda **k: [r for r in rows if all(r.get(a) == b for a, b in k.items())]
    count = Counter(key(r) for r in rows if r['kind'] in ('save', 'reference', 'groups', 'arm', 'void')); dup = {k: v for k, v in count.items() if v > 1}
    want = {'void': 9, 'save': 12, 'reference': 12, 'groups': 36, 'arm': 114}; have = Counter(k[0] for k in count)
    complete = not dup and all(have[k] == v for k, v in want.items()) and bool(by(kind='end')) and all(r['passed'] for r in by(kind='check')) and bool(by(kind='check'))
    print(f'rows: {dict(have)} (want {want}); duplicates {len(dup)}; end row {bool(by(kind="end"))}; checks passed {all(r["passed"] for r in by(kind="check"))}: {"COMPLETE" if complete else "INCOMPLETE: no marks"}')
    out = {'complete': complete, 'yardstick': {}, 'e': [], 'best': {}, 'controls': {}, 'marks': {}, 'notes': []}
    Cs = {r['C'] for r in by(kind='arm')}; commons = {r['common'] for r in by(kind='arm')}
    if len(Cs) != 1 or len(commons) != 1:
        raise SystemExit(f'cycles or common steps differ between arms: {Cs} {commons}')
    C, common = Cs.pop(), commons.pop(); n_of = lambda e: common+SMOOTH*C+e*NARROW*C; e_of = lambda n: (n-common-SMOOTH*C)/(NARROW*C)
    need = {'real': n_of(SECONDS), 'planted': n_of(PLANT_MIN)}
    print(f'C = {C} cycles; e = (n* - {common} - {SMOOTH*C}) / {NARROW*C}; a yardstick is readable if its cut lies at n >= {need["real"]:.0f} (real bed, e = {SECONDS}) or {need["planted"]:.0f} (planted bed, e = {PLANT_MIN}) on all 3 seeds')
    YARD = (('dev-A loss', 1, 'dev_loss'), ('probe loss', 3, 'probe_loss'))
    for b in ('real', 'planted'):
        for p in POINTS:
            refs = {r['seed']: r for r in by(kind='reference', bed=b, point=p)}; use = None; fits = {}
            for name, col, field in YARD:
                f = {s: cut_fit(r['curve'], col) for s, r in refs.items()}; cut = {s: (v[0][-1] if v else None) for s, v in f.items()}
                ok = len(refs) == 3 and all(v is not None and v >= need[b] for v in cut.values())
                out['yardstick'][f'{b} {p} {name}'] = {'cut_at': cut, 'readable': ok}; fits[name] = f
                if ok and use is None:
                    use = name
            out['yardstick'][f'{b} {p}'] = use or 'unreadable'
            print(f'{b}, point {p}: yardstick {use or "UNREADABLE"} (' + '; '.join(f'{name}: cut at n = {out["yardstick"][f"{b} {p} {name}"]["cut_at"]}' for name, _, _ in YARD) + ')')
            for name, col, field in YARD:
                if not out['yardstick'][f'{b} {p} {name}']['readable']:
                    continue
                for r in by(kind='arm', bed=b, point=p):
                    n, how = crossing(*fits[name][r['seed']], r[field]); ref = refs[r['seed']]['curve']; acc = float(np.interp(n, [c[0] for c in ref], [c[2] for c in ref]))
                    out['e'].append({'bed': b, 'point': p, 'yardstick': name, 'marked': name == use, 'seed': r['seed'], 'grouping': r['grouping'], 'rate': r['rate'], 'n_star': n, 'how': how,
                                     'e': e_of(n), 'arm_dev_acc': r['dev_acc'], 'reference_dev_acc_at_n_star': acc})
    E = {}
    for x in out['e']:
        E.setdefault((x['bed'], x['point'], x['yardstick'], x['grouping'], x['rate']), []).append(x)
    for (b, p, name, gname, r), xs in E.items():
        if r == 0. or len(xs) != 3:
            continue
        k = f'{b} {p} {name} {gname}'; per = out['best'].setdefault(k, {'per_rate': {}})
        per['per_rate'][r] = median3([(x['e'], x['how'] == 'exact') for x in xs]); per.setdefault('seeds', {})[r] = sorted((x['seed'], round(x['e'], 4), x['how']) for x in xs)
    for k, v in out['best'].items():
        r = max(v['per_rate'], key=lambda q: (v['per_rate'][q][0], -q)); v['rate'] = r; v['e'] = v['per_rate'][r]; v['edge'] = 'top' if r == max(RATES_N) else ('bottom' if r == min(RATES_N) else None)
    def star(b, p, gname):
        name = out['yardstick'].get(f'{b} {p}'); v = out['best'].get(f'{b} {p} {name} {gname}'); return (tuple(v['e']) if v else None)
    for p in POINTS:
        name = out['yardstick'].get(f'real {p}'); xs = E.get(('real', p, name, 'random', 0.), [])
        if len(xs) == 3:
            out['controls'][f'null {p}'] = {'median': float(np.median([x['e'] for x in xs])), 'seeds': {x['seed']: x['e'] for x in xs}, 'spread': max(x['e'] for x in xs)-min(x['e'] for x in xs)}
    pc1 = {p: (at_least(max(star('planted', p, 'coupling'), star('planted', p, 'similar')), PLANT_MIN) if star('planted', p, 'coupling') and star('planted', p, 'similar') else False) for p in POINTS}
    pc2 = {p: (beats(star('planted', p, 'coupling'), star('planted', p, 'random')) if star('planted', p, 'coupling') and star('planted', p, 'random') else False) for p in POINTS}
    readable = [p for p in POINTS if star('real', p, 'coupling') is not None]
    null = bool(readable) and all(f'null {p}' in out['controls'] and abs(out['controls'][f'null {p}']['median']) <= NULL_TOL for p in readable)
    settings = {}
    for r in by(kind='void'):
        us = [c[0] for c in r['curve']]
        for j, tau in enumerate(TAUS):
            acc = [c[1+j] for c in r['curve']]; hit = None
            for i in range(1, len(acc)):
                if acc[i] >= T_A and acc[i-1] >= T_A:
                    i0 = i-1; hit = us[i0] if i0 == 0 or acc[i0-1] >= T_A else us[i0-1]+(us[i0]-us[i0-1])*(T_A-acc[i0-1])/(acc[i0]-acc[i0-1]); break
            settings.setdefault(f'rate {r["rate"]:g} tau {tau}', []).append({'seed': r['seed'], 'work': hit, 'best_acc': max(acc)})
    hits = {k: sum(x['work'] is not None for x in v) for k, v in settings.items()}; void = any(h >= 2 for h in hits.values())
    out['controls'] |= {'PC1 planted, the measure can see a saving': pc1, 'PC2 planted, the measure can see a better grouping': pc2, 'null control': null,
                        'void check': {'void': void, 'hits of 3 per setting': hits, 'best accuracy per setting': {k: max(x['best_acc'] for x in v) for k, v in settings.items()}}}
    PC1, PC2 = all(v is True for v in pc1.values()), all(v is True for v in pc2.values())
    alive = {p: [at_least(star('real', p, g), KILL) for g in GROUPINGS] for p in readable}
    if not complete:
        m1 = m2 = 'INCOMPLETE'
    elif not (PC1 and null and readable):
        m1 = 'UNCLEAR'
    elif any(True in alive[p] for p in readable):
        m1 = 'WORKS'
    elif len(readable) == len(POINTS) and all(all(a is False for a in alive[p]) for p in readable):
        m1 = 'FAILS'
    else:
        m1 = 'UNCLEAR'
    beat = {p: beats(star('real', p, 'coupling'), star('real', p, 'random')) for p in readable}
    if m1 == 'INCOMPLETE':
        pass
    elif m1 == 'FAILS':
        m2 = 'FAILS'
    elif m1 == 'UNCLEAR' or not PC2:
        m2 = 'UNCLEAR'
    elif any(beat[p] is True and at_least(star('real', p, 'coupling'), KILL) is True for p in readable):
        m2 = 'WORKS'
    elif len(readable) == len(POINTS) and all(beat[p] is False for p in readable):
        m2 = 'FAILS'
    else:
        m2 = 'UNCLEAR'
    notes = out['notes']
    for p in readable:
        top = max(GROUPINGS, key=lambda g: star('real', p, g)[0]); v = out['best'][f'real {p} {out["yardstick"][f"real {p}"]} {top}']; seeds = v['seeds'][v['rate']]; nl = out['controls'].get(f'null {p}', {})
        notes.append(f'real {p}: best cell {top} at rate {v["rate"]:g}, e* {v["e"][0]:.3f} ({"exact" if v["e"][1] else "lower bound"}), seeds {seeds}; null median {nl.get("median", float("nan")):.3f}, spread {nl.get("spread", float("nan")):.3f}')
        if v['edge']:
            notes.append(f'real {p}: the best rate of {top} lies at the {v["edge"]} edge of the narrow-rate grid; a FAILS there is weaker (RULES 5)')
        if m1 == 'WORKS' and v['e'][0] >= KILL:
            if v['e'][0] < BREAK_EVEN:
                notes.append(f'real {p}: e* is above .11 but below this build\'s break-even .123: saves no work in this build')
            if any(e < KILL for _, e, _ in seeds) or (nl and v['e'][0]-KILL < nl['spread']):
                notes.append(f'real {p}: WORKS at the noise level (a seed below .11, or the margin above .11 smaller than the null arm\'s spread)')
        if nl:
            diffs = [x['e']-nl['seeds'][x['seed']] for x in E.get(('real', p, out['yardstick'][f'real {p}'], top, v['rate']), [])]
            notes.append(f'real {p}: e of the best cell minus the same seed\'s null e: median {float(np.median(diffs)):.3f}' + (' (crosses .11 against e*)' if (np.median(diffs) >= KILL) != (v['e'][0] >= KILL) else ''))
    out['marks'] = {'design (Mark 1)': m1, 'coupling (Mark 2)': m2, 'bed void': void, 'one GPU seconds, e* >= .26 (reported only)': {p: max(star('real', p, g)[0] for g in GROUPINGS) >= SECONDS for p in readable}}
    print('\nbest narrow rate per grouping, median of 3 seeds (marked yardstick first):')
    for k, v in sorted(out['best'].items(), key=lambda kv: (kv[0].split()[0], kv[0].split()[1], kv[0].split()[2] != (out['yardstick'].get(' '.join(kv[0].split()[:2])) or '').split()[0])):
        print(f'  {k}: e* {v["e"][0]:.3f}{"" if v["e"][1] else " (lower bound)"} at rate {v["rate"]:g}; per rate ' + ', '.join(f'{r:g}: {x[0]:.3f}{"" if x[1] else "+"}' for r, x in sorted(v['per_rate'].items())))
    print('controls:', json.dumps(out['controls'], default=str)); print('notes:'); [print('  '+n) for n in notes]
    print('MARKS:', json.dumps(out['marks'], default=str))
    print('VERDICT: ' + ('VOID (the narrow net alone reaches the target; Design A cannot be judged on this bed) ' if void else '') + f'design {m1} ("not killed, screen" if WORKS), coupling {m2}')
    json.dump(out, open(Path(path).with_suffix('.judge.json'), 'w'), indent=1, default=str); return 0


def check_small() -> int:
    """CPU, 64 bits, width 32, made-up images: the self-checks, groups found in a planted copy, and one short cycle arm and reference."""
    torch.set_default_dtype(torch.float64); cfg = Config(width=32, w_or=40., work=6., common=4, n_max=64, every=8, probe=512, coupling_times=1, void_share=.05)
    images = data.made_up((6000, 500, 500), dtype=torch.float64); d = data.features(images, 1, cfg.shape.width)
    c = checks(d, cfg, 1e-9); print(json.dumps(c))
    big, true = planted_start(cfg.shape, 5, 'cpu', torch.float64); t = trainer(d, 5, cfg); t.w.flat.copy_(big.flat)
    while t.meter.u < 80:                                           # past the 78 u in which the output biases train
        t.ordinary()
    rec = {k: recovered(groups_of(k, t, cfg, 5, .2)[0], true) for k in GROUPINGS}; print('planted groups recovered:', rec)
    rows = {'dev': torch.arange(d.sizes[0], d.sizes[0]+d.sizes[1]), 'probe': torch.arange(512)}; snap = snapshot(t)
    lev = Levels(cfg.shape, true); arm = v_arm(t, snap, lev, 1e-3, cfg, rows); ref = reference(t, snap, cfg, rows); print('arm', {k: arm[k] for k in ('C', 'work_u', 'alpha_ones', 'dev_loss')}, 'reference points', len(ref['curve']))
    null = v_arm(t, snap, lev, 0., cfg, rows); print('null arm alpha ones (must be 0):', null['alpha_ones'])
    vr = void_run(d, 1, 1e-3, cfg, {'dev': rows['dev']}); print('void run scorings', len(vr['curve']), 'last', vr['curve'][-1])
    ok = c['passed'] and rec['coupling'] >= .75 and rec['similar'] == 1. and rec['random'] < .5 and null['alpha_ones'] == 0 and arm['C'] >= 1
    print('CHECK', 'PASSED' if ok else 'FAILED'); return 0 if ok else 4


def main(argc: int, *argv: str) -> int:
    if argc >= 2 and argv[1] == 'check':
        return check_small()
    if argc == 3 and argv[1] in ('run', 'dryrun'):
        return run(argv[2], argv[1] == 'dryrun')
    if argc == 3 and argv[1] == 'judge':
        return judge(argv[2])
    print(__doc__); return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
