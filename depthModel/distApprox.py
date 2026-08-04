import torch
import torch.nn as nn
from typing import List
from model import Model


class DistApprox(nn.Module):
    def __init__(self, distList:List[float], M:Model, eps:float=1e-7) -> None:
        super().__init__()
        if len(distList) < 3:
            raise ValueError("distList must contain at least 3 distances")

        self.M, self.eps = M, eps
        self.register_buffer(
            "distances",
            torch.tensor(sorted(distList), dtype=torch.float32)
        )
        


    def forward(self, image:torch.Tensor) -> torch.Tensor:
        '''
        image -> Shape(B, C, H, W)

        returns -> Shape(B, H, W)
        '''
        B = image.shape[0]

        probs = torch.stack([
            self.M(image, d.expand(B))
            for d in self.distances
        ])                                              # Shape(D, B, H, W)

        D = probs.shape[0]
        peakIdx = probs.argmax(dim=0).clamp(1, D-2)

        leftIdx, rightIdx = peakIdx-1, peakIdx+1

        pLeft = probs.gather(0, leftIdx.unsqueeze(0)).squeeze(0)
        pCenter = probs.gather(0, peakIdx.unsqueeze(0)).squeeze(0)
        pRight = probs.gather(0, rightIdx.unsqueeze(0)).squeeze(0)

        useLeft = pLeft >= pRight

        dLeft, dCenter, dRight = (
            self.distances[leftIdx],
            self.distances[peakIdx],
            self.distances[rightIdx]
        )

        dl = torch.where(useLeft, dLeft, dCenter)
        dr = torch.where(useLeft, dCenter, dRight)

        pl = torch.where(useLeft, pLeft, pCenter).clamp(self.eps, 1.0)
        pr = torch.where(useLeft, pCenter, pRight).clamp(self.eps, 1.0)

        al, ar = torch.sqrt(-2*torch.log(pl)), torch.sqrt(-2*torch.log(pr))

        return dl + ((dr-dl)*al/(al+ar).clamp_min(self.eps))