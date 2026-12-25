"""Shared definitions for the backward-threading experiments (T-series, see ../SPEC.md).

Frozen once SPEC.md is written: experiment scripts import this module and must not change it.

Notation (1-based hidden layers, as in SPEC.md):
- A base net has hidden layers 1..L and an output layer. `base.layers[k-1]` is hidden layer k,
  `base.layers[-1]` is the output layer. h_0 = x, h_k = phi_k(h_{k-1}).
  Plain MLP (`common.MLP`):  phi_k(h) = relu(W_k h + b_k).
  Residual MLP (`ResMLP`):   phi_1(x) = relu(W_1 x + b_1); phi_k(h) = h + relu(W_k h + b_k) for k >= 2.
- A thread (i, j), i < j, feeds the output of hidden layer j back into the INPUT of hidden layer i and
  runs layers i..j again, T passes in total (T = 1 is the plain net). u = h_{i-1} is the original input
  of layer i; z is the output of layer j from the previous pass. Pass t >= 2 feeds layer i with:
    rep: z                          (replace; no new parameters)
    add: u + alpha z                (input injection; one scalar alpha)
    lin: u + F z                    (F: new linear map, no bias)
    mlp: u + G2 relu(G1 z + c1) + c2  (two new layers on the backward path)
  With path_init='zero' (F = 0, G2 = 0, c2 = 0, alpha = 0) the looped net computes exactly the base
  function at any T: fine-tuning starts from the trained net. path_init='random' gives the path a fresh
  He-uniform init (the "untrained loop" control).
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PG_CODE = os.path.join(os.path.dirname(ROOT), 'partition_gradient', 'code')
if PG_CODE not in sys.path:
    sys.path.insert(0, PG_CODE)
import common as C  # noqa: E402  (shared test bed of partition_gradient; frozen)

RESULTS = os.path.join(ROOT, 'results')


# ----------------------------------------------------------------------------- base nets

def _he_uniform_(lin: nn.Linear, g: torch.Generator, scale: float = 1.0) -> None:
    bound = scale * math.sqrt(6.0 / lin.in_features)
    with torch.no_grad():
        lin.weight.uniform_(-bound, bound, generator=g)
        if lin.bias is not None:
            lin.bias.zero_()


class ResMLP(nn.Module):
    """Residual ReLU MLP: phi_1(x) = relu(W_1 x + b_1); phi_k(h) = h + relu(W_k h + b_k), k = 2..L.

    Residual branch weights use He-uniform scaled by 1/sqrt(L - 1) so the residual stream stays bounded.
    """
    residual = True

    def __init__(self, d_in, width, L, n_out, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dims = [d_in] + [width] * L + [n_out]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        for k, lin in enumerate(self.layers):
            is_branch = 1 <= k <= L - 1
            _he_uniform_(lin, g, 1.0 / math.sqrt(max(1, L - 1)) if is_branch else 1.0)

    def forward(self, x):
        for k in range(1, len(self.layers)):
            x = phi(self, k, x)
        out = self.layers[-1](x)
        return out.squeeze(-1) if out.shape[-1] == 1 else out


def is_residual(base) -> bool:
    return bool(getattr(base, 'residual', False))


def n_hidden(base) -> int:
    return len(base.layers) - 1


def phi(base, k: int, h):
    """Hidden layer k (1-based) of `base` applied to h."""
    lin = base.layers[k - 1]
    if is_residual(base) and k >= 2:
        return h + F.relu(lin(h))
    return F.relu(lin(h))


def plain_forward_hidden(base, x):
    """List [h_1, ..., h_L] of the plain (unlooped) base."""
    hs, h = [], x
    for k in range(1, n_hidden(base) + 1):
        h = phi(base, k, h)
        hs.append(h)
    return hs


# ----------------------------------------------------------------------------- the loop

class Looped(nn.Module):
    """Base net with hidden layer j's output threaded back into hidden layer i's input, T passes."""

    VARIANTS = ('rep', 'add', 'lin', 'mlp')

    def __init__(self, base, i, j, T, variant, path_init='zero', alpha0=None, seed=0,
                 train_alpha=True):
        super().__init__()
        L = n_hidden(base)
        if not (1 <= i < j <= L):
            raise ValueError(f'need 1 <= i < j <= L, got i={i} j={j} L={L}')
        if variant not in self.VARIANTS:
            raise ValueError(variant)
        if T < 1:
            raise ValueError('T >= 1')
        self.base, self.i, self.j, self.T, self.variant = base, i, j, T, variant
        self.path_init = path_init
        d_u = base.layers[i - 1].in_features      # input width of layer i
        w_j = base.layers[j - 1].out_features     # output width of layer j
        if variant in ('rep', 'add') and d_u != w_j:
            raise ValueError(f'{variant} needs in(i) == out(j): {d_u} != {w_j}')
        g = torch.Generator().manual_seed(1_000_003 + seed)
        if variant == 'add':
            a0 = (0.0 if path_init == 'zero' else 1.0) if alpha0 is None else float(alpha0)
            self.alpha = nn.Parameter(torch.tensor(a0), requires_grad=train_alpha)
        elif variant == 'lin':
            self.Fp = nn.Linear(w_j, d_u, bias=False)
            if path_init == 'zero':
                nn.init.zeros_(self.Fp.weight)
            else:
                _he_uniform_(self.Fp, g)
        elif variant == 'mlp':
            self.G1 = nn.Linear(w_j, w_j)
            self.G2 = nn.Linear(w_j, d_u)
            _he_uniform_(self.G1, g)
            if path_init == 'zero':
                nn.init.zeros_(self.G2.weight)
                nn.init.zeros_(self.G2.bias)
            else:
                _he_uniform_(self.G2, g)

    def path_parameters(self):
        """The new parameters on the backward path (empty for 'rep')."""
        if self.variant == 'add':
            return [self.alpha]
        if self.variant == 'lin':
            return [self.Fp.weight]
        if self.variant == 'mlp':
            return list(self.G1.parameters()) + list(self.G2.parameters())
        return []

    def feedback(self, u, z):
        v = self.variant
        if v == 'rep':
            return z
        if v == 'add':
            return u + self.alpha * z
        if v == 'lin':
            return u + self.Fp(z)
        return u + self.G2(F.relu(self.G1(z)))

    def forward(self, x, T=None, trace=False):
        T = self.T if T is None else T
        base = self.base
        h = x
        for k in range(1, self.i):
            h = phi(base, k, h)
        u = h
        z = u
        zs = []
        for t in range(T):
            if t > 0:
                z = self.feedback(u, z)
            for k in range(self.i, self.j + 1):
                z = phi(base, k, z)
            if trace:
                zs.append(z)
        h = z
        for k in range(self.j + 1, n_hidden(base) + 1):
            h = phi(base, k, h)
        out = base.layers[-1](h)
        out = out.squeeze(-1) if out.shape[-1] == 1 else out
        return (out, zs) if trace else out

    def macs(self, T=None) -> int:
        """Multiply-accumulates per example (linear maps only; activations, adds ignored)."""
        T = self.T if T is None else T
        lay = self.base.layers
        pre = sum(lay[k - 1].in_features * lay[k - 1].out_features for k in range(1, self.i))
        blk = sum(lay[k - 1].in_features * lay[k - 1].out_features for k in range(self.i, self.j + 1))
        post = sum(lay[k - 1].in_features * lay[k - 1].out_features
                   for k in range(self.j + 1, n_hidden(self.base) + 1))
        out = lay[-1].in_features * lay[-1].out_features
        path = 0
        if self.variant == 'lin':
            path = self.Fp.in_features * self.Fp.out_features
        elif self.variant == 'mlp':
            path = (self.G1.in_features * self.G1.out_features + self.G2.in_features * self.G2.out_features)
        return pre + T * blk + (T - 1) * path + post + out


class Adapted(nn.Module):
    """Control with the same new parameters as a looped path but NO loop: h_j <- h_j + P(h_j).

    kind 'lin': P(z) = A z (w_j x w_j, no bias); kind 'mlp': P(z) = A2 relu(A1 z + c1) + c2.
    Last layer zero-initialised (function-preserving) unless path_init='random'.
    Parameter count equals the looped path's exactly when in(i) == out(j) (i >= 2); reported otherwise.
    """

    def __init__(self, base, j, kind, path_init='zero', seed=0):
        super().__init__()
        self.base, self.j, self.kind = base, j, kind
        w = base.layers[j - 1].out_features
        g = torch.Generator().manual_seed(2_000_003 + seed)
        if kind == 'lin':
            self.A = nn.Linear(w, w, bias=False)
            if path_init == 'zero':
                nn.init.zeros_(self.A.weight)
            else:
                _he_uniform_(self.A, g)
        elif kind == 'mlp':
            self.A1, self.A2 = nn.Linear(w, w), nn.Linear(w, w)
            _he_uniform_(self.A1, g)
            if path_init == 'zero':
                nn.init.zeros_(self.A2.weight)
                nn.init.zeros_(self.A2.bias)
            else:
                _he_uniform_(self.A2, g)
        else:
            raise ValueError(kind)

    def path_parameters(self):
        return list(self.A.parameters()) if self.kind == 'lin' else (list(self.A1.parameters())
                                                                     + list(self.A2.parameters()))

    def forward(self, x):
        base, h = self.base, x
        for k in range(1, n_hidden(base) + 1):
            h = phi(base, k, h)
            if k == self.j:
                h = h + (self.A(h) if self.kind == 'lin' else self.A2(F.relu(self.A1(h))))
        out = base.layers[-1](h)
        return out.squeeze(-1) if out.shape[-1] == 1 else out

    def macs(self) -> int:
        m = plain_macs(self.base)
        w = self.base.layers[self.j - 1].out_features
        return m + (w * w if self.kind == 'lin' else 2 * w * w)


def plain_macs(net) -> int:
    return sum(l.in_features * l.out_features for l in net.layers)


def deepen(base, after_j: int, n_new: int):
    """Function-preserving deeper copy of a trained base: n_new identity hidden layers inserted after
    hidden layer `after_j` (plain MLP: relu(I h + 0) = h since h >= 0; residual: zero branch).

    Used as the FLOP-matched plain control for post-hoc fine-tuning (more parameters, no weight tying).
    """
    import copy
    net = copy.deepcopy(base)
    w = base.layers[after_j - 1].out_features
    new = []
    for _ in range(n_new):
        lin = nn.Linear(w, w)
        with torch.no_grad():
            if is_residual(base):
                lin.weight.zero_()
            else:
                lin.weight.copy_(torch.eye(w))
            lin.bias.zero_()
        new.append(lin)
    layers = list(net.layers)
    net.layers = nn.ModuleList(layers[:after_j] + new + layers[after_j:])
    return net


class PlainDeep(nn.Module):
    """Plain or residual MLP with arbitrary hidden widths (for parameter / FLOP matched controls)."""

    def __init__(self, d_in, widths, n_out, seed=0, residual=False):
        super().__init__()
        if residual:
            assert len(set(widths)) == 1, 'residual control needs equal widths'
            self.inner = ResMLP(d_in, widths[0], len(widths), n_out, seed=seed)
        else:
            self.inner = C.MLP(d_in, widths, n_out, seed=seed)
        self.layers = self.inner.layers
        self.residual = residual

    def forward(self, x):
        return self.inner(x)


# ----------------------------------------------------------------------------- tasks

def pointer_task(n=6, K=3, n_val=5000, n_test=5000, seed=0, with_K=False, Kmax=8):
    """Pointer chasing (iterative positive control). A random function pi: [n] -> [n] with no
    self-loops (pi(a) uniform over the other n - 1 nodes) and a start node s. Input: one-hot rows of pi
    (n*n values) then one-hot s (n values) [then one-hot K - 1 (Kmax values) if with_K]. Label:
    pi^K(s) in {0..n-1}. Training data is drawn fresh each step (`pointer_batch`); val and test are
    fixed seeded sets. Returns a task dict like common.TASKS (n_out = n) plus a sampler.
    """
    def make(m, gen, Ks):
        pi = torch.randint(0, n - 1, (m, n), generator=gen)
        ar = torch.arange(n).expand(m, n)
        pi = pi + (pi >= ar).long()                     # skip self: uniform over the other nodes
        s = torch.randint(0, n, (m,), generator=gen)
        cur = s.clone()
        Kt = torch.as_tensor(Ks).expand(m) if np.ndim(Ks) == 0 else torch.as_tensor(Ks)
        out = cur.clone()
        for step in range(int(Kt.max())):
            nxt = pi[torch.arange(m), cur]
            cur = torch.where(step < Kt, nxt, cur)
        out = cur
        parts = [F.one_hot(pi, n).reshape(m, n * n).float(), F.one_hot(s, n).float()]
        if with_K:
            parts.append(F.one_hot(Kt - 1, Kmax).float())
        return torch.cat(parts, 1), out

    gv = torch.Generator().manual_seed(40_000 + seed)
    gt = torch.Generator().manual_seed(50_000 + seed)
    Xva, yva = make(n_val, gv, K)
    Xte, yte = make(n_test, gt, K)
    d_in = n * n + n + (Kmax if with_K else 0)

    def sampler(bs, gen, Ks=None):
        return make(bs, gen, K if Ks is None else Ks)

    return dict(name=f'pointer_n{n}_K{K}', n_out=n, d_in=d_in, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                sampler=sampler, make=make, n=n, K=K, with_K=with_K, Kmax=Kmax)


def task_randlabel(seed, N=2000, d=20):
    """Capacity probe: N Gaussian points, labels uniform at random (nothing to generalise).
    Only training accuracy means anything; val / test are fresh random-label sets (chance 0.5)."""
    rng = np.random.default_rng(60_000 + seed)
    X = rng.normal(size=(N + 2000, d)).astype(np.float32)
    y = rng.integers(0, 2, size=N + 2000).astype(np.int64)
    t = lambda a: torch.tensor(a)
    return dict(name=f'randlabel_N{N}', n_out=1, d_in=d, Xtr=t(X[:N]), ytr=t(y[:N]),
                Xva=t(X[N:N + 1000]), yva=t(y[N:N + 1000]), Xte=t(X[N + 1000:]), yte=t(y[N + 1000:]))


# ----------------------------------------------------------------------------- records

class Recorder(C.Recorder):
    """common.Recorder writing to backward_threading/results/<name>.jsonl."""

    def __init__(self, name, code_paths):
        os.makedirs(RESULTS, exist_ok=True)
        self.path = os.path.join(RESULTS, f'{name}.jsonl')
        self.code = C.code_identity(*code_paths)
        self.f = open(self.path, 'a', buffering=1)


def read_jsonl(name):
    with open(os.path.join(RESULTS, f'{name}.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]
