import torch
import numpy as np
import torch.nn as nn
from src.universal.structures import CamConfig


def makeRayTensor(config:CamConfig, H:int, W:int, optimize:bool=False) -> torch.Tensor:

    def getUnitRay(K_inv:np.ndarray, u:float, v:float) -> np.ndarray:
        r = K_inv @ np.array([u, v, 1], dtype=np.float64)
        return r/np.linalg.norm(r)

    R = np.array([
                  getUnitRay(config.intrinsicInv(), float(x), float(y)) 
                  for y in range(H) for x in range(W)
                 ],
                  dtype=np.float64)
    
    return torch.from_numpy(R) if optimize else torch.tensor(R)


class rayEncoder(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        pass

        # for later when we take intrinsics into account