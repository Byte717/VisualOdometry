"""Local training of one group (SPEC 5.4). Each builder returns `grads(h)`: the gradient of step h for the group's own rows, at the present weights."""
import torch

from net import Weights, adam, forward, gradients, probabilities, rate_at


def exact(w: Weights, data, images: torch.Tensor, span: list):
    """Full forward pass and signal, new images every step. images: steps x batch."""
    return lambda h: gradients(w, data.x[images[h]], data.t[images[h]], span)


class Cut:
    """The cut step. One full pass over the pool stores what the other groups do; afterwards the group computes its own units only.
    Logits: o0 + V_g a_g - V0_g a0_g (the repaired form). `rest[l]` is r_l: the signal that reaches the group's units of layer l through units of other groups.
    Loss of one image (Amendment 1, A3): max(0, cross-entropy + sum_l <r_l, a_l - a0_l>). Below 0 it gives no gradient at all: a cross-entropy cannot be lower, but the linear part has no lower end of its own.
    `at_floor` counts the images that were stopped, over all steps."""

    def __init__(self, w: Weights, data, pool: torch.Tensor, order: torch.Tensor, span: list):
        self.w, self.span, self.order, L = w, span, order, w.shape.layers; self.at_floor = 0
        self.t = data.t[pool]; self.a, o = forward(w, data.x[pool]); s, e = span[-1]
        self.fixed = o-self.a[-1][:, s:e]@w.U[s:e]                      # logits without the group's own share
        d = ((probabilities(o, w.shape)-self.t)@w.U.T)*(self.a[-1] > 0); self.rest = [None]*L
        for l in range(L-1, 0, -1):                                     # three pieces of one product: the work of the full signal, no more
            s, e = span[l]; below = slice(*span[l-1])
            others = d[:, :s]@w.W[l, :s]+d[:, e:]@w.W[l, e:]
            self.rest[l-1] = others[:, below].clone()
            d = (others+d[:, s:e]@w.W[l, s:e])*(self.a[l] > 0)

    def __call__(self, h: int) -> list[torch.Tensor]:
        return self.gradients(self.order[h])

    def gradients(self, j: torch.Tensor) -> list[torch.Tensor]:
        w, span, L = self.w, self.span, self.w.shape.layers; inputs, own, rest, loss = [], [], [], 0.
        for l, (s, e) in enumerate(span):
            x = self.a[l][j]
            if l:
                below = slice(*span[l-1]); rest.append(self.rest[l-1][j]); loss = loss+((own[-1]-x[:, below])*rest[-1]).sum(1); x[:, below] = own[-1]
            inputs.append(x); own.append(torch.addmm(w.b[l, s:e], x, w.W[l, s:e].T).relu_())
        s, e = span[-1]; o, t = self.fixed[j]+own[-1]@w.U[s:e], self.t[j]; loss = loss-(o.view(len(o), w.shape.heads, w.shape.classes).log_softmax(-1).flatten(1)*t).sum(1)
        stopped = loss < 0; self.at_floor = self.at_floor+stopped.sum(); share = (~stopped).to(o)[:, None]/len(j); error = (probabilities(o, w.shape)-t)*share
        out = [own[-1].T@error]; d = (error@w.U[s:e].T)*(own[-1] > 0)
        for l in range(L-1, -1, -1):
            out += [d.sum(0), d.T@inputs[l]]
            if l:
                d = (d@w.W[l, slice(*span[l]), slice(*span[l-1])]+rest[l-1]*share)*(own[l-1] > 0)
        return out[::-1]


def cut_layer(w: Weights, data, pool: torch.Tensor, order: torch.Tensor, span: list):
    """The cheap form for a group that is one whole layer: only the input of that layer is stored; everything above it stays exact."""
    layer = next(l for l, (s, e) in enumerate(span) if e > s); x, t = data.x[pool], data.t[pool]
    for l in range(layer):
        x = torch.addmm(w.b[l], x, w.W[l].T).relu_()
    return lambda h: gradients(w, x[order[h]], t[order[h]], span, first=layer)


def train(w: Weights, m: Weights, v: Weights, span: list, grads, steps: int, done: int, rate: float, early: int, mask: Weights = None):
    """`steps` Adam steps on the rows of span. Returns the whole move and the move of the first `early` steps; w is put back, Adam's averages stay changed."""
    rows, first, second = w.rows(span), m.rows(span), v.rows(span); start = torch._foreach_mul(rows, 1.); start_move = None
    keep = mask.rows(span) if mask else None
    for h in range(steps):
        g = grads(h)
        if keep:
            torch._foreach_mul_(g, keep)
        adam(rows, g, first, second, done+h+1, rate_at(rate, done+h+1))
        if h+1 == early:
            start_move = torch._foreach_sub(rows, start)
    move = torch._foreach_sub(rows, start); torch._foreach_copy_(rows, start)
    return move, start_move
