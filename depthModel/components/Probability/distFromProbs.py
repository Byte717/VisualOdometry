import numpy as np
from math import sqrt, log
from typing import Dict, Tuple


def distLoop(imageDims:Tuple[int, int], probMaps:Dict[float, np.ndarray]) -> np.ndarray:
    '''
    probmaps = {
        d : M(F, d) -> Shape(height, width)
    }

    Complexity: O(Height * Width * len(probMaps) + len(probMaps) * log(len(probMaps)))
    '''
    height, width = imageDims
    res = np.ndarray(imageDims, dtype=np.float32)
    points = sorted(((d, prob_map) for d, prob_map in probMaps.items()),key=lambda x: x[0])

    for i in range(height):
        for j in range(width):

            peak_idx = max(range(len(points)), key=lambda k: points[k][1][i, j])
            left, center, right = points[peak_idx - 1], points[peak_idx], points[peak_idx + 1]

            (dl, plMap), (dr, prMap) = (
                (left, center)
                if left[1][i, j] >= right[1][i, j]
                else (center, right)
            )

            pl, pr = float(plMap[i, j]), float(prMap[i,j])
            al, ar = sqrt(-2*log(pl)), sqrt(-2*log(pr))
            res[i,j] = (((dr-dl)*al)/(ar+al)) + dl

    return res



def distNumpy(imageDims:Tuple[int, int], probMaps:Dict[float, np.ndarray]) -> np.ndarray:
    '''
    same as above but gpt magic!!!    
    '''
    height, width = imageDims
    points = sorted(probMaps.items())
    distances = np.asarray([d for d, _ in points], dtype=np.float32)
    maps = np.stack([m for _, m in points]).astype(np.float32)
    rows, cols = np.arange(height)[:, None], np.arange(width)[None, :]
    peak_idx = np.argmax(maps, axis=0)
    left_idx, right_idx = peak_idx - 1, peak_idx + 1
    p_left, p_center, p_right = maps[left_idx, rows, cols], maps[peak_idx, rows, cols], maps[right_idx, rows, cols]
    use_left = p_left >= p_right
    dl = np.where(use_left, distances[left_idx], distances[peak_idx])
    dr = np.where(use_left, distances[peak_idx], distances[right_idx])
    pl = np.where(use_left, p_left, p_center)
    pr = np.where(use_left, p_center, p_right)
    al, ar = np.sqrt(-2.0*np.log(pl)), np.sqrt(-2.0*np.log(pr))
    res = dl+(dr-dl)*al/(al+ar)
    return res.astype(np.float32)
