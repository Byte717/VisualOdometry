"""T3 helpers: train G nets of identical architecture at once ("stacked"), then score them with the
frozen code.

Why: the T3 grid is large and the machine is shared; one batched matmul per layer for G nets is several
times faster than G separate small nets on one CPU thread.

How it stays faithful to the frozen definitions:
- every net is BUILT with the frozen constructors (`common.MLP`, `tcommon.Looped`), so the init is
  exactly theirs;
- its parameters are copied into stacked tensors with a leading model axis g = 0..G-1 and trained with
  `torch.baddbmm` (the same affine maps, the same ReLU, the same loop order as `tcommon.Looped.forward`);
- the loss is the sum over g of each net's own mean cross-entropy, so each net's gradient is exactly the
  gradient of its own loss; the optimiser (`MultiOpt`) is element-wise, so each net gets exactly its own
  Adam or SGD-momentum update (PyTorch's formulas; checked against torch.optim in t3_test.py);
- after training the weights are copied back into the original modules, which are scored with the
  frozen forward (`common.evaluate`). `max_diff` checks stacked forward == frozen forward.
No learning-rate schedule is used anywhere, so the state after s steps of a longer run is the state of an
s-step run with the same seed (used to read the 5000-step point out of a 20000-step run).
"""
import math
import time

import torch
import torch.nn.functional as F

import tcommon as T
from tcommon import C


def p_of(variant: str) -> int:
    """Number of path layers p (rep/add 0, lin 1, mlp 2), as in SPEC T2 plain-flop."""
    return {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}[variant]


def _stack(ts):
    return torch.stack([t.detach() for t in ts]).clone().requires_grad_(True)


class StackMLP:
    """Stacked copy of G nets that are all `common.MLP` or all `tcommon.Looped(common.MLP)` with the
    same shape and loop configuration."""

    def __init__(self, mods):
        self.mods = mods
        self.G = len(mods)
        m0 = mods[0]
        self.looped = isinstance(m0, T.Looped)
        bases = [m.base if self.looped else m for m in mods]
        self.nh = len(bases[0].layers) - 1
        nL = self.nh + 1
        self.W = [_stack([b.layers[k].weight for b in bases]) for k in range(nL)]
        self.b = [_stack([b.layers[k].bias for b in bases]) for k in range(nL)]
        self.path = {}
        if self.looped:
            for m in mods:
                assert (m.i, m.j, m.T, m.variant) == (m0.i, m0.j, m0.T, m0.variant)
            self.i, self.j, self.T, self.variant = m0.i, m0.j, m0.T, m0.variant
            v = self.variant
            if v == 'add':
                self.path['alpha'] = _stack([m.alpha for m in mods])
                self.path['alpha'].requires_grad_(bool(m0.alpha.requires_grad))
            elif v == 'lin':
                self.path['Fp'] = _stack([m.Fp.weight for m in mods])
            elif v == 'mlp':
                self.path['G1w'] = _stack([m.G1.weight for m in mods])
                self.path['G1b'] = _stack([m.G1.bias for m in mods])
                self.path['G2w'] = _stack([m.G2.weight for m in mods])
                self.path['G2b'] = _stack([m.G2.bias for m in mods])

    def params(self):
        ps = self.W + self.b + list(self.path.values())
        return [p for p in ps if p.requires_grad]

    def zero_grad(self):
        for p in self.params():
            p.grad = None

    def _aff(self, k0, h):
        """Affine map of layer index k0 (0-based in base.layers) for all nets: h (G, B, in)."""
        return torch.baddbmm(self.b[k0].unsqueeze(1), h, self.W[k0].transpose(1, 2))

    def phi(self, k, h):
        return F.relu(self._aff(k - 1, h))

    def feedback(self, u, z):
        v, P = self.variant, self.path
        if v == 'rep':
            return z
        if v == 'add':
            return u + P['alpha'].view(-1, 1, 1) * z
        if v == 'lin':
            return u + torch.bmm(z, P['Fp'].transpose(1, 2))
        hid = F.relu(torch.baddbmm(P['G1b'].unsqueeze(1), z, P['G1w'].transpose(1, 2)))
        return u + torch.baddbmm(P['G2b'].unsqueeze(1), hid, P['G2w'].transpose(1, 2))

    def forward(self, X, Tex=None):
        """X: (G, B, d_in). Tex: optional (G, B) per-example pass counts (looped nets only); an example
        with Tex = t keeps z after its t-th pass (identical to running its group with T = t)."""
        if not self.looped:
            h = X
            for k in range(1, self.nh + 1):
                h = self.phi(k, h)
            return self._aff(self.nh, h)
        h = X
        for k in range(1, self.i):
            h = self.phi(k, h)
        u = h
        z = u
        Tmax = self.T if Tex is None else int(Tex.max())
        for t in range(Tmax):
            zn = self.feedback(u, z) if t > 0 else z
            for k in range(self.i, self.j + 1):
                zn = self.phi(k, zn)
            if Tex is None or t == 0:
                z = zn
            else:
                z = torch.where((t < Tex).unsqueeze(-1), zn, z)
        h = z
        for k in range(self.j + 1, self.nh + 1):
            h = self.phi(k, h)
        return self._aff(self.nh, h)

    @torch.no_grad()
    def write_back(self):
        for g, m in enumerate(self.mods):
            base = m.base if self.looped else m
            for k, lay in enumerate(base.layers):
                lay.weight.copy_(self.W[k][g])
                lay.bias.copy_(self.b[k][g])
            if self.looped:
                v, P = self.variant, self.path
                if v == 'add':
                    m.alpha.copy_(P['alpha'][g])
                elif v == 'lin':
                    m.Fp.weight.copy_(P['Fp'][g])
                elif v == 'mlp':
                    m.G1.weight.copy_(P['G1w'][g]); m.G1.bias.copy_(P['G1b'][g])
                    m.G2.weight.copy_(P['G2w'][g]); m.G2.bias.copy_(P['G2b'][g])

    @torch.no_grad()
    def max_diff(self, Xs):
        """max over nets of max |stacked logits - frozen-module logits| on Xs[g] (call after write_back).
        Non-finite outputs (diverged nets) are skipped and reported as nan."""
        X = torch.stack(Xs)
        out = self.forward(X)
        worst = 0.0
        for g, m in enumerate(self.mods):
            ref = m(Xs[g])
            if not (torch.isfinite(ref).all() and torch.isfinite(out[g]).all()):
                return float('nan')
            worst = max(worst, float((out[g] - ref).abs().max()))
        return worst


class MultiOpt:
    """Element-wise optimiser for stacked parameters: net g uses Adam (PyTorch defaults, betas
    (0.9, 0.999), eps 1e-8, no weight decay) or SGD with momentum 0.9 (dampening 0), with its own lr.
    Reproduces torch.optim.Adam / torch.optim.SGD per net (checked in t3_test.py)."""

    def __init__(self, params, kinds, lrs, momentum=0.9, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        G = len(kinds)
        assert all(p.shape[0] == G for p in self.params)
        self.is_adam = torch.tensor([k == 'adam' for k in kinds])
        self.lr = torch.tensor([float(x) for x in lrs], dtype=torch.float32)
        self.any_adam = bool(self.is_adam.any())
        self.any_sgd = bool((~self.is_adam).any())
        self.mom, self.betas, self.eps = momentum, betas, eps
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.buf = [torch.zeros_like(p) for p in self.params]

    @staticmethod
    def _shape(x, p):
        return x.view(-1, *([1] * (p.dim() - 1)))

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        bc1 = 1 - b1 ** self.t
        bc2s = math.sqrt(1 - b2 ** self.t)
        for p, m, v, buf in zip(self.params, self.m, self.v, self.buf):
            g = p.grad
            if g is None:
                continue
            lr = self._shape(self.lr, p)
            if self.any_adam:
                m.lerp_(g, 1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                adam = m / (v.sqrt() / bc2s).add_(self.eps) / bc1
            if self.any_sgd:
                if self.t == 1:
                    buf.copy_(g)
                else:
                    buf.mul_(self.mom).add_(g)
            if self.any_adam and self.any_sgd:
                upd = torch.where(self._shape(self.is_adam, p), adam, buf)
            else:
                upd = adam if self.any_adam else buf
            p.sub_(lr * upd)


def n_params(mod) -> int:
    return C.n_params(mod)


def macs_of(mod) -> int:
    return mod.macs() if isinstance(mod, T.Looped) else T.plain_macs(mod)


@torch.no_grad()
def score(mod, X, y, n_out, chance, Tex_groups=None):
    """Accuracy and loss with the frozen forward. Non-finite logits -> (chance, nan, False)."""
    out = mod(X)
    if not bool(torch.isfinite(out).all()):
        return chance, float('nan'), False
    acc, loss = C.evaluate(mod, X, y, n_out)
    return acc, loss, True


def majority_rate(y) -> float:
    return float(torch.bincount(y).max()) / len(y)


def train_stack(mods, kinds, lrs, batch_fn, steps, ckpts, on_ckpt, n_out, tex_fn=None, log=None,
                log_every=2000):
    """Train G nets stacked. batch_fn(step) -> (X (G,B,d), y (G,B)[, Tex (G,B)]).
    At every step in ckpts: write back, then on_ckpt(step, S, bad, elapsed) (bad: per-net diverged).
    Returns the StackMLP."""
    S = StackMLP(mods)
    opt = MultiOpt(S.params(), kinds, lrs)
    bad = torch.zeros(S.G, dtype=torch.bool)
    t0 = time.time()
    for step in range(1, steps + 1):
        bt = batch_fn(step)
        X, y = bt[0], bt[1]
        Tex = bt[2] if len(bt) > 2 else None
        out = S.forward(X, Tex)
        lossv = F.cross_entropy(out.reshape(-1, n_out), y.reshape(-1), reduction='none').view(S.G, -1).mean(1)
        bad |= ~torch.isfinite(lossv.detach())
        S.zero_grad()
        lossv.sum().backward()
        opt.step()
        if log is not None and step % log_every == 0:
            log(f'  step {step} loss {[round(float(x), 3) for x in lossv.detach()[:6]]} '
                f'bad {int(bad.sum())} {time.time() - t0:.0f}s')
        if step in ckpts:
            S.write_back()
            on_ckpt(step, S, bad.clone(), time.time() - t0)
    return S
