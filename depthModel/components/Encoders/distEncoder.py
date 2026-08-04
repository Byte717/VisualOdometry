import torch
import torch.nn as nn
from math import sin, cos, pi, pow

'''

 Cpu example for learning only, gpt fixed it for torch
def fourierFeatures(d:float, K:int=6):
    features = [d]
    for i in range(K):
        freq = 2*pi*d*pow(2,i)
        features.append(sin(freq))
        features.append(cos(freq))

    return torch.tensor(features) 

class DistEncoder(nn.Module):
    def __init__(self, KFeatures=8,*args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.k = KFeatures
        

    def forward(self, x) -> torch.Tensor:
        return fourierFeatures(x.flatten()[0].item())

'''


class DistEncoder(nn.Module):
    def __init__(
        self,
        KFeatures: int = 8,
        tokenDim: int = 2**14,
    ):
        super().__init__()

        inputDim = 1 + 2 * KFeatures

        self.frequencies = 2.0 ** torch.arange(
            KFeatures,
            dtype=torch.float32,
        )
        self.register_buffer("frequencies", self.frequencies)

        self.project = nn.Sequential(
            nn.Linear(inputDim, 256),
            nn.SiLU(),
            nn.Linear(256, tokenDim),
        )

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        """
        d: [B] or [B, 1]

        returns:
        [B, tokenDim]
        """
        d = d.reshape(-1, 1).float()

        angles = (
            2.0
            * torch.pi
            * d
            * self.frequencies.unsqueeze(0)
        )

        features = torch.cat(
            (
                d,
                torch.sin(angles),
                torch.cos(angles),
            ),
            dim=-1,
        )

        return self.project(features)