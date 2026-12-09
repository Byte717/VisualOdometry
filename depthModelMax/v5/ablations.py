"""Executable matrix used by the campaign scheduler.

E and F share the backbone, head, projection and anchor. F adds independent
branch losses. G and Gshared share all training objectives except how they
decide when teacher scale and shape can supervise.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    arm: str
    capacity: str
    seed: int = 0
    tuning: str = 'conventional'

    @property
    def id(self):
        suffix = '.lora' if self.tuning == 'lora' else ''
        return f'{self.arm}.{self.capacity}.s{self.seed}{suffix}'


# Start both high-capacity and efficient hypotheses early. Finish the seed-zero
# controls on identical within-capacity streams before distributing spare time.
MATCHED = (
    Arm('G', 'vitl'), Arm('G', 'vitb'),
    *(Arm(a, 'vitb') for a in ('B', 'C', 'D', 'E', 'F', 'Eraw', 'Gshared')),
    Arm('B', 'vitl'), Arm('E', 'vitl'), Arm('F', 'vitl'), Arm('G', 'vitl', tuning='lora'),
    *(Arm(a, 'vitb', seed) for seed in (1, 2) for a in ('E', 'F')),
)
PRETRAINED = ('A.vitb', 'A.vitl')
CALIBRATION = ('H.vitb.scalar_depth', 'H.vitb.affine_inverse_depth', 'H.vitl.scalar_depth', 'H.vitl.affine_inverse_depth')
