import numpy as np
from typing import *
from dataclasses import dataclass


global universalType
universalType = np.float32


@dataclass
class CamConfig:
    fx:float
    fy:float
    cx:float
    cy:float
    s:float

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

def motionFind(ptsBefore:InterestPoints, ptsAfter:InterestPoints, specs:CamConfig):
    fx, fy, cx, cy = specs.fx, specs.fy, specs.cx, specs.cy
    P = np.array([
                    [
                     (pt[2]*(pt[0] - cx))/fx,
                     (pt[2]*(pt[1] - cy))/fy,
                      pt[2]
                    ]
                    for pt in ptsBefore
                ], 
                 dtype=universalType)
            
    P_Prime = np.array([
                    [
                     (pt[2]*(pt[0] - cx))/fx,
                     (pt[2]*(pt[1] - cy))/fy,
                      pt[2]
                    ]
                    for pt in ptsAfter
                ], 
                 dtype=universalType)

    avgP, avgP_Prime = np.mean(P, axis=0), np.mean(P_Prime, axis=0)
    Q, Q_Prime = P - avgP, P_Prime - avgP_Prime
    H = Q.T @ Q_Prime
    U, S, VT = np.linalg.svd(H)
    V = VT.T
    Rotation = V @ U.T
    if np.linalg.det(Rotation) < 0:
        VT[-1, :] *= -1
        Rotation = V @ U.T
    translation = avgP_Prime - Rotation @ avgP
    return Rotation, translation




if __name__ == '__main__':

    rng = np.random.default_rng(42)

    specs = CamConfig(
        fx=525.0,
        fy=525.0,
        cx=320.0,
        cy=240.0,
        s=0.0,
    )

    n = 10

    xs = rng.uniform(0, 640, size=n)
    ys = rng.uniform(0, 480, size=n)
    depths = rng.uniform(0.5, 5.0, size=n)

    pts_before_data = np.column_stack([xs, ys, depths]).astype(np.float32)

    dx = rng.normal(5.0, 1.0, size=n)
    dy = rng.normal(-3.0, 1.0, size=n)
    dz = rng.normal(0.1, 0.05, size=n)

    pts_after_data = np.column_stack([
        xs + dx,
        ys + dy,
        depths + dz,
    ]).astype(np.float32)

    ptsBefore = InterestPoints(timestamp=0.0, data=pts_before_data)
    ptsAfter = InterestPoints(timestamp=1.0, data=pts_after_data)

    motionFind(ptsBefore, ptsAfter, specs)

    exit(0)