"""Leaders, trained together (SPEC 5.6): a small quadratic model of the loss in one number per direction, fitted on fresh images and pooled over rounds.
Directions: the whole move D_g of each group, or its early part E_g and the rest F_g. Order: group by group, early before late."""
import torch

from net import BrokenDown, Weights, forward, probabilities

POOLED_IMAGES, RIDGE, CLIP = 8192, .05, 1.25


def clipped(alpha) -> float:
    """Share of the leader factors that sit on a limit. If it is large, the leader step is close to one fixed factor."""
    a = torch.as_tensor(alpha); return float(((a <= 0) | (a >= CLIP)).double().mean())


def swapped(old: Weights, new: Weights, span: list) -> Weights:
    """old with one group's rows taken from new."""
    def mix(a, b, s, e):
        return a if e == s else b if e-s == len(a) else torch.cat([a[:s], b[s:e], a[e:]])
    w = object.__new__(Weights); w.shape, w.flat, w.c = old.shape, None, old.c
    w.W = [mix(old.W[l], new.W[l], s, e) for l, (s, e) in enumerate(span)]; w.b = [mix(old.b[l], new.b[l], s, e) for l, (s, e) in enumerate(span)]
    w.U = mix(old.U, new.U, *span[-1]); return w


def statistics(old: Weights, moved: list[Weights], spans: list, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sums over the images x of J_v^T C J_w and J_v^T (y - p). moved: the weights after [whole move] or after [early part, whole move] of all groups."""
    o0 = forward(old, x)[1]; p = probabilities(o0, old.shape); J = []
    for span in spans:
        o = [o0]+[forward(swapped(old, new, span), x)[1] for new in moved]; J += [b-a for a, b in zip(o, o[1:])]
    J = torch.stack(J); heads = J.view(len(J), len(x), old.shape.heads, -1); q = p.view(len(x), old.shape.heads, -1)
    curved = ((heads-(heads*q).sum(-1, keepdim=True))*q).flatten(2).flatten(1)       # C J, head by head
    J = J.flatten(1); return J@curved.T, J@(t-p).flatten()


class Pool:
    """A and b over rounds, with exponential weights worth about 8,192 images."""

    def __init__(self, groups: int, directions: int):
        self.groups, self.k = groups, directions; self.A = self.b = self.weight = 0.

    def add(self, A: torch.Tensor, b: torch.Tensor, images: int) -> None:
        """A, b: means over this round's images of all GPUs."""
        keep = max(0., 1-images/POOLED_IMAGES)
        self.A, self.b, self.weight = keep*self.A+A.double().cpu(), keep*self.b+b.double().cpu(), keep*self.weight+1

    def forget_names(self) -> None:
        """New groups: replace A and b by their average over all renamings of the groups."""
        if not self.weight:
            return
        G, k = self.groups, self.k; A = self.A.view(G, k, G, k); same = torch.einsum('gagb->ab', A)/G; other = (A.sum((0, 2))-same*G)/(G*(G-1))
        eye = torch.eye(G, dtype=A.dtype)[:, None, :, None]
        self.A = (eye*same[None, :, None, :]+(1-eye)*other[None, :, None, :]).reshape(G*k, G*k); self.b = self.b.view(G, k).mean(0).repeat(G)

    def solve(self) -> torch.Tensor:
        A, b = self.A/self.weight, self.b/self.weight; rho = RIDGE*A.diagonal().mean()
        alpha, singular = torch.linalg.solve_ex(A+rho*torch.eye(len(A), dtype=A.dtype), b+rho/self.groups)
        if singular or not torch.isfinite(alpha).all():
            raise BrokenDown('leader system without a finite solution')
        return alpha.clamp(0, CLIP).view(self.groups, self.k)
