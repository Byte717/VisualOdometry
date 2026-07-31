from typing import Tuple
from math import sqrt, log


Point = Tuple[float, float]



def distFromP(p1: Point, p2: Point) -> float:
    (dl, pl), (dr, pr) = p1, p2
    al, ar = sqrt(-2*log(pl)), sqrt(-2*log(pr))
    return (((dr-dl)*al)/(ar+al)) + dl