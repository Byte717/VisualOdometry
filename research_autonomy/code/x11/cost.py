"""Counted work and counted bytes of X11, all in one place (SPEC section 4). Work in multiply-adds, summed over all GPUs; u = one ordinary step with 512 images.
Bytes are the mean per GPU over the four GPUs, with 4 bytes per number, also in the 64-bit code checks."""
from collections import Counter

from net import Shape, everything

BYTES = 4


def count(span: list) -> list[int]:
    return [e-s for s, e in span]


def forward(shape: Shape, first: int = 0) -> int:
    return (shape.layers-first)*shape.width**2+shape.width*shape.outputs


def step(shape: Shape, span: list, first: int = 0) -> int:
    """One image through net.gradients."""
    own = count(span); lowest = min(l for l, k in enumerate(own) if k); n, C = shape.width, shape.outputs
    return forward(shape, first)+n*C+(shape.layers-1-lowest)*n*n+sum(own)*n+own[-1]*C


def cut_step(shape: Shape, span: list) -> int:
    """One image through local.Cut.gradients: own units only. The last two terms: the loss itself, which the step has to know since Amendment 1 (its linear part and its cross-entropy)."""
    own = count(span); n, C = shape.width, shape.outputs
    return 2*(sum(own)*n+own[-1]*C)+own[-1]*C+sum(i*j for i, j in zip(own, own[1:]))+sum(own[:-1])+C


def pool_pass(shape: Shape, span: list) -> int:
    """One pool image: forward pass, full signal, and the group's own share of the logits."""
    return forward(shape)+shape.width*shape.outputs+(shape.layers-1)*shape.width**2+count(span)[-1]*shape.outputs


def leader(shape: Shape, directions: int) -> int:
    """One leader image: 1 + directions forward passes, then the small system."""
    return (1+directions)*forward(shape)+directions*(directions+3)*shape.outputs


class Meter:
    def __init__(self, shape: Shape, gpus: int):
        self.gpus, self.unit, self.madds, self.sent = gpus, 512*step(shape, everything(shape)), Counter(), Counter()

    def work(self, part: str, madds: float) -> None:
        self.madds[part] += madds

    def send(self, part: str, numbers: float) -> None:
        """numbers = all numbers that leave a GPU, summed over the GPUs."""
        self.sent[part] += numbers*BYTES/self.gpus

    @property
    def u(self) -> float:
        return sum(self.madds.values())/self.unit

    def summary(self) -> dict:
        return {'u_by_part': {k: v/self.unit for k, v in self.madds.items()}, 'megabytes_per_gpu': {k: v/1e6 for k, v in self.sent.items()}}
