import numpy as np
from typing import *
from dataclasses import dataclass


@dataclass
class CamConfig:
    fx:float
    fy:float
    cx:float
    cy:float
    s:float=0

    def intrinsic(self) -> np.ndarray:
        return np.array([[self.fx, self.s, self.cx],
                         [0,    self.fy,   self.cy],
                         [0,         0,          1]], dtype=np.float64)
    
    def intrinsicInv(self):
        return np.linalg.inv(self.intrinsic())

@dataclass
class InterestPoints:
    timestamp:float
    data:np.ndarray


    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, key):
        return self.data[key]
    
    def __setitem__(self, key, value):
        assert isinstance(value, np.ndarray)
        assert value.shape == (3, )
        self.data[key] = value

    def __iter__(self):
        self._iter_idx = 0
        return self

    def __next__(self):
        if self._iter_idx >= len(self):
            raise StopIteration

        item = self.data[self._iter_idx]
        self._iter_idx += 1
        return item

    def add(self, x, y, depth):
        pt = np.array([x, y, depth], dtype=np.float64)
        self.data = np.vstack([self.data, pt])

    @classmethod
    def fromList(cls, timestamp, points):
        data = np.array(points, dtype=np.float64)
        assert data.ndim == 2
        assert data.shape[1] == 3
        return cls(timestamp=timestamp, data=data)