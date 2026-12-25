"""Shared test bed for the partition (idea 1) and gradient-importance (idea 2) explorations.

Everything is small, CPU-only and single-threaded on purpose: the machine is shared with
heavy jobs from other sessions. No downloads: data is synthetic or sklearn's bundled digits.

Conventions
- Binary tasks use one logit and BCE; multi-class tasks use K logits and cross-entropy.
- Every task returns train / val / test splits. Tuning and analysis use val only; test is
  read once per (method, seed) for the final table.
- Seeds: `seed` fixes data, init and minibatch order. Different methods with the same seed
  share the same data split and the same base model (paired comparisons).
"""
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')


def setup(threads: int = 1) -> None:
    """Single-threaded torch; call at the top of every script."""
    torch.set_num_threads(threads)
    os.environ.setdefault('OMP_NUM_THREADS', str(threads))


# ----------------------------------------------------------------------------- data

def _split(X, y, rng, n_train, n_val, n_test, extra=None):
    idx = rng.permutation(len(X))
    a, b, c = n_train, n_train + n_val, n_train + n_val + n_test
    out = {}
    for name, sl in (('tr', idx[:a]), ('va', idx[a:b]), ('te', idx[b:c])):
        out['X' + name] = torch.tensor(X[sl], dtype=torch.float32)
        out['y' + name] = torch.tensor(y[sl])
        if extra is not None:
            out['g' + name] = torch.tensor(extra[sl])
    return out


def task_planted(seed: int, n_train=6000, n_val=3000, n_test=20000, d=20, K=4, flip=0.03, sep=4.0):
    """Positive control for partitioning: K sub-populations, each with its OWN linear rule.

    x = mu_k + z, z ~ N(0, I_d); y = 1[w_k . z > 0], label flipped with prob `flip`.
    Labels are balanced 1:1 by symmetry. `g*` holds the true sub-population (diagnostics only:
    no method may use it for training or routing).
    """
    rng = np.random.default_rng(10_000 + seed)
    n = n_train + n_val + n_test
    mu = rng.normal(0, sep / math.sqrt(2), size=(K, d))
    W = rng.normal(size=(K, d))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    g = rng.integers(0, K, size=n)
    z = rng.normal(size=(n, d))
    X = mu[g] + z
    y = (np.einsum('nd,nd->n', z, W[g]) > 0).astype(np.int64)
    fl = rng.random(n) < flip
    y[fl] = 1 - y[fl]
    D = _split(X.astype(np.float32), y, rng, n_train, n_val, n_test, extra=g)
    D.update(name='planted', n_out=1, d_in=d, bayes=1 - flip)
    return D


def task_global(seed: int, n_train=6000, n_val=3000, n_test=20000, d=20, r=4, flip=0.03):
    """Negative control for partitioning: ONE global curved rule, no sub-populations.

    y = 1[x^T A x > median], A = U diag(s) U^T of rank r with mixed signs. Balanced by the median.
    """
    rng = np.random.default_rng(20_000 + seed)
    n = n_train + n_val + n_test
    U, _ = np.linalg.qr(rng.normal(size=(d, r)))
    s = np.array([1.0, -1.0, 0.7, -0.7][:r] + [0.5] * max(0, r - 4))
    X = rng.normal(size=(n, d)).astype(np.float32)
    q = np.einsum('nd,dr,r,er,ne->n', X, U, s, U, X)
    y = (q > np.median(q)).astype(np.int64)
    fl = rng.random(n) < flip
    y[fl] = 1 - y[fl]
    D = _split(X, y, rng, n_train, n_val, n_test)
    D.update(name='global', n_out=1, d_in=d, bayes=1 - flip)
    return D


def _digits(seed: int):
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    rng = np.random.default_rng(30_000 + seed)
    return X, y, rng


def task_digits_binary(seed: int):
    """sklearn 8x8 digits (bundled, 1797 images): {0..4} vs {5..9}, about 1:1. 60/20/20 split."""
    X, y, rng = _digits(seed)
    yb = (y >= 5).astype(np.int64)
    n = len(X)
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    D = _split(X, yb, rng, n_tr, n_va, n - n_tr - n_va, extra=y)
    mu, sd = D['Xtr'].mean(0), D['Xtr'].std(0) + 1e-3
    for k in ('Xtr', 'Xva', 'Xte'):
        D[k] = (D[k] - mu) / sd
    D.update(name='digits2', n_out=1, d_in=64, bayes=None)
    return D


def task_digits10(seed: int, n_train=None):
    """sklearn digits, 10 classes, 60/20/20 split (optionally a smaller train set)."""
    X, y, rng = _digits(seed)
    n = len(X)
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    D = _split(X, y.astype(np.int64), rng, n_tr, n_va, n - n_tr - n_va)
    if n_train is not None:
        D['Xtr'], D['ytr'] = D['Xtr'][:n_train], D['ytr'][:n_train]
    mu, sd = D['Xtr'].mean(0), D['Xtr'].std(0) + 1e-3
    for k in ('Xtr', 'Xva', 'Xte'):
        D[k] = (D[k] - mu) / sd
    D.update(name='digits10', n_out=10, d_in=64, bayes=None)
    return D


TASKS = {
    'planted': task_planted,
    'global': task_global,
    'digits2': task_digits_binary,
    'digits10': task_digits10,
}


# ----------------------------------------------------------------------------- models

class MLP(nn.Module):
    """Plain ReLU MLP. `layers` is an nn.ModuleList of Linear layers; hidden() returns activations."""

    def __init__(self, d_in, widths, n_out, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        dims = [d_in] + list(widths) + [n_out]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        with torch.no_grad():
            for L in self.layers:  # He-uniform for ReLU, seeded explicitly; zero biases
                bound = math.sqrt(6.0 / L.in_features)
                L.weight.uniform_(-bound, bound, generator=g)
                L.bias.zero_()

    def forward(self, x):
        for L in self.layers[:-1]:
            x = F.relu(L(x))
        out = self.layers[-1](x)
        return out.squeeze(-1) if out.shape[-1] == 1 else out

    def hidden(self, x):
        """List of post-ReLU activations of every hidden layer."""
        hs = []
        for L in self.layers[:-1]:
            x = F.relu(L(x))
            hs.append(x)
        return hs


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def loss_fn(out, y, n_out):
    if n_out == 1:
        return F.binary_cross_entropy_with_logits(out, y.float())
    return F.cross_entropy(out, y)


@torch.no_grad()
def evaluate(model, X, y, n_out):
    out = model(X)
    loss = loss_fn(out, y, n_out).item()
    pred = (out > 0).long() if n_out == 1 else out.argmax(-1)
    return float((pred == y).float().mean()), loss


class Batches:
    """Seeded with-replacement-free minibatch stream over a fixed index set (epochs reshuffled)."""

    def __init__(self, n, bs, seed, idx=None):
        self.idx = np.arange(n) if idx is None else np.asarray(idx)
        self.bs = min(bs, len(self.idx))
        self.rng = np.random.default_rng(seed)
        self.perm, self.pos = self.rng.permutation(self.idx), 0

    def __next__(self):
        if self.pos + self.bs > len(self.perm):
            self.perm, self.pos = self.rng.permutation(self.idx), 0
        b = self.perm[self.pos:self.pos + self.bs]
        self.pos += self.bs
        return torch.as_tensor(b)

    def __iter__(self):
        return self


def sgd_steps(model, X, y, n_out, batches, steps, lr, momentum=0.9, opt=None, hook=None):
    """Run `steps` plain SGD(momentum) steps. Returns the optimizer (so callers can continue).

    hook(step, model) is called after every step if given.
    """
    if opt is None:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    model.train()
    for s in range(steps):
        b = next(batches)
        opt.zero_grad(set_to_none=True)
        loss_fn(model(X[b]), y[b], n_out).backward()
        opt.step()
        if hook is not None:
            hook(s, model)
    return opt


def train_to_target(model, D, target_val_acc, lr, bs=64, seed=0, max_steps=20000, check_every=25):
    """Train until val accuracy first reaches `target_val_acc` (the "weak 80% base model").

    Returns (steps_used, val_acc). If the target is never reached, returns max_steps.
    """
    batches = Batches(len(D['Xtr']), bs, seed)
    opt = None
    steps = 0
    while steps < max_steps:
        opt = sgd_steps(model, D['Xtr'], D['ytr'], D['n_out'], batches, check_every, lr, opt=opt)
        steps += check_every
        acc, _ = evaluate(model, D['Xva'], D['yva'], D['n_out'])
        if acc >= target_val_acc:
            return steps, acc
    return steps, evaluate(model, D['Xva'], D['yva'], D['n_out'])[0]


# ----------------------------------------------------------------------------- statistics

def paired_ci(diffs, n_boot=10000, seed=0, alpha=0.05):
    """Mean of per-seed paired differences with a percentile bootstrap CI over seeds."""
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {'mean': float(d.mean()), 'lo': float(lo), 'hi': float(hi), 'n': int(len(d)),
            'wins': int((d > 0).sum()), 'losses': int((d < 0).sum())}


def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b).statistic
    return float(r)


# ----------------------------------------------------------------------------- records

def code_identity(*paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        with open(p, 'rb') as f:
            h.update(f.read())
    return h.hexdigest()[:16]


class Recorder:
    """Append-only JSONL writer, flushed after every line (partial results survive a crash)."""

    def __init__(self, name, code_paths):
        os.makedirs(RESULTS, exist_ok=True)
        self.path = os.path.join(RESULTS, f'{name}.jsonl')
        self.code = code_identity(*code_paths)
        self.f = open(self.path, 'a', buffering=1)

    def write(self, **row):
        row.setdefault('code', self.code)
        row.setdefault('t', time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()
        os.fsync(self.f.fileno())


def read_jsonl(name):
    path = os.path.join(RESULTS, f'{name}.jsonl')
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
