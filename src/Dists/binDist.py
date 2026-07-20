import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from typing import Tuple
from src.universal.structures import CamConfig
import numpy as np


def findDists(pt1:Tuple[float, float], 
              pt2:Tuple[float, float], 
              camDist:float, 
              specs:CamConfig
            ):
    x1, y1 = pt1
    x2, y2 = pt2
    fx, fy, cx, cy = specs.fx, specs.fy, specs.cx, specs.cy
    Z = (fx*camDist)/(x1-x2)
    a, b = (x1-cx)/fx, (y1-cy)/fy
    c, d = (x2-cx)/fx, (y2-cy)/fy
    D1 = Z*np.sqrt(a*a + b*b + 1)
    D2 = Z*np.sqrt(c*c + d*d + 1)
    return D1, D2

def find3dPoint(pt1:Tuple[float, float], 
                pt2:Tuple[float, float], 
                camDist:float, 
                specs:CamConfig
               ):
    x1, y1 = pt1
    x2, y2 = pt2
    fx, fy, cx, cy = specs.fx, specs.fy, specs.cx, specs.cy
    a, b = (x1-cx)/fx, (y1-cy)/fy
    c, d = (x2-cx)/fx, (y2-cy)/fy
    D1, D2 = findDists(pt1, pt2, camDist, specs)
    r1, r2 = np.array([a, b, 1], dtype=np.float32), np.array([c, d, 1], dtype=np.float32)
    r1Norm, r2Norm = r1/np.linalg.norm(r1), r2/np.linalg.norm(r2)
    P1, P2 = D1*r1Norm, np.array([camDist, 0, 0])+ D2*r2Norm
    return P1, P2
