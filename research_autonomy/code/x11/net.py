"""The network of X11 by hand (SPEC section 3): weights, forward pass, backward signal, gradients of any share of the units, Adam."""
import math
from typing import NamedTuple

import torch

from data import rng


class BrokenDown(ArithmeticError):
    """The net is damaged so far that this run cannot go on. The run ends there; a target not reached by then is missed. The same for every arm (Amendment 1, A3)."""


class Shape(NamedTuple):
    width: int = 1568
    layers: int = 4
    classes: int = 10
    heads: int = 1              # separate classifiers side by side: 1 here, 4 in the planted net of Stage 1a

    @property
    def outputs(self) -> int:
        return self.classes*self.heads

    @property
    def size(self) -> int:
        return self.layers*self.width*(self.width+1)+self.outputs*(self.width+1)


class Weights:
    """One flat vector with views. W[l][i], b[l][i]: incoming weights and bias of unit i of layer l; U[i]: outgoing weights of unit i of the last layer; c: output biases.
    A group owns rows only, so all it owns is a few contiguous pieces."""

    def __init__(self, shape: Shape, flat: torch.Tensor):
        n, L, C = shape.width, shape.layers, shape.outputs; W, b, U, c = flat.split([L*n*n, L*n, n*C, C])
        self.shape, self.flat, self.W, self.b, self.U, self.c = shape, flat, W.view(L, n, n), b.view(L, n), U.view(n, C), c

    def zeros(self) -> 'Weights':
        return Weights(self.shape, torch.zeros_like(self.flat))

    def copy(self) -> 'Weights':
        return Weights(self.shape, self.flat.clone())

    def rows(self, span: list, bias: bool = False) -> list[torch.Tensor]:
        """Views of all weights of the units span[l] = (first, last+1) of every layer."""
        out = []
        for l, (s, e) in enumerate(span):
            if e > s:
                out += [self.W[l, s:e], self.b[l, s:e]]
        s, e = span[-1]
        return out+([self.U[s:e]] if e > s else [])+([self.c] if bias else [])

    def permuted(self, order: torch.Tensor) -> 'Weights':
        """The same network with unit order[l][i] moved to place i of layer l."""
        new = self.zeros(); new.c.copy_(self.c); new.U.copy_(self.U[order[-1]])
        for l in range(self.shape.layers):
            rows = self.W[l].index_select(0, order[l]); new.b[l] = self.b[l][order[l]]
            new.W[l] = rows.index_select(1, order[l-1]) if l else rows
        return new


def everything(shape: Shape) -> list:
    return [(0, shape.width)]*shape.layers


def start_weights(shape: Shape, seed: int, device: str = 'cpu', dtype=torch.float32, mask: Weights = None) -> Weights:
    """He initialisation (variance 2 / inputs), biases zero. mask: 1 for the links that exist; only these count as inputs."""
    w = Weights(shape, torch.zeros(shape.size, device=device, dtype=dtype)); g = rng(seed, 'start weights')
    for part in (w.W, w.U):
        part.copy_(torch.randn(part.shape, generator=g, dtype=torch.float64)*math.sqrt(2/shape.width))
    if mask:
        w.W.mul_(mask.W*(shape.width/mask.W.sum(-1, keepdim=True)).sqrt()); w.U.mul_(mask.U*(shape.width/mask.U.sum(0)).sqrt())
    return w


def forward(w: Weights, x: torch.Tensor, first: int = 0) -> tuple[list, torch.Tensor]:
    """a[l] = input of layer l, a[-1] = output of the last hidden layer; and the logits. x is the input of layer `first`."""
    a = [None]*first+[x]
    for l in range(first, w.shape.layers):
        a.append(torch.addmm(w.b[l], a[l], w.W[l].T).relu_())
    return a, torch.addmm(w.c, a[-1], w.U)


def probabilities(o: torch.Tensor, shape: Shape) -> torch.Tensor:
    return o.view(len(o), shape.heads, shape.classes).softmax(-1).view(len(o), -1)


def loss(o: torch.Tensor, t: torch.Tensor, shape: Shape) -> torch.Tensor:
    return -(o.view(len(o), shape.heads, shape.classes).log_softmax(-1).flatten(1)*t).sum(1).mean()


def signals(w: Weights, a: list, error: torch.Tensor) -> list[torch.Tensor]:
    """Derivative of the loss at the input of every unit, one tensor per layer."""
    d = [(error@w.U.T)*(a[-1] > 0)]
    for l in range(w.shape.layers-1, 0, -1):
        d.append((d[-1]@w.W[l])*(a[l] > 0))
    return d[::-1]


def gradients(w: Weights, x: torch.Tensor, t: torch.Tensor, span: list, first: int = 0, bias: bool = False) -> list[torch.Tensor]:
    """Mean gradient for the rows of span, in the order of Weights.rows. The signal goes down only as far as the span needs it."""
    a, o = forward(w, x, first); error = (probabilities(o, w.shape)-t)/len(x)
    lowest = min(l for l, (s, e) in enumerate(span) if e > s); s, e = span[-1]
    out = ([error.sum(0)] if bias else [])+([a[-1][:, s:e].T@error] if e > s else [])
    d = (error@w.U.T)*(a[-1] > 0)
    for l in range(w.shape.layers-1, lowest-1, -1):
        s, e = span[l]
        if e > s:
            own = d[:, s:e]; out += [own.sum(0), own.T@a[l]]
        if l > lowest:
            d = (d@w.W[l])*(a[l] > 0)
    return out[::-1]


def adam(rows: list, grads: list, m: list, v: list, step: int, rate: float) -> None:
    """One Adam step (0.9, 0.999, 1e-8, no weight decay) by the same single kernel for every arm."""
    count = torch.full((), float(step), device=rows[0].device)
    torch._fused_adam_(rows, grads, m, v, [], [count]*len(rows), amsgrad=False, lr=rate, beta1=.9, beta2=.999, weight_decay=0., eps=1e-8, maximize=False)


def rate_at(rate: float, step: int) -> float:
    return rate*min(1., step/100)
