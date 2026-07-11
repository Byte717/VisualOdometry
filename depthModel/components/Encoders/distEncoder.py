import torch
import torch.nn as nn
from math import sin, cos, pi, pow


def fourierFeatures(d:float, K:int=6):
    features = [d]
    for i in range(K):
        freq = 2*pi*d*pow(2,i)
        features.append(sin(freq))
        features.append(cos(freq))

    return torch.tensor(features)