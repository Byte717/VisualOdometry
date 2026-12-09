"""Training-set-fitted calibration baselines, with no labels at inference."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Tuple


@dataclass(frozen=True)
class Calibration:
    kind: str
    a: float
    b: float
    examples: int
    weight_sum: float
    fitting_role: str = 'train'
    positive_everywhere: bool = False

    def to_dict(self):
        return asdict(self)

    def predict(self, depth: float) -> float:
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError('input depth must be finite and positive')
        if self.kind == 'scalar_depth':
            result = self.a * depth
            if not math.isfinite(result) or result <= 0:
                raise ValueError('scalar calibration produced a nonpositive or nonfinite depth')
            return result
        if self.kind == 'affine_inverse_depth':
            inv = self.a / depth + self.b
            if not math.isfinite(inv) or inv <= 0:
                raise ValueError('affine inverse-depth prediction is nonpositive; extrapolation is invalid')
            return 1.0 / inv
        raise ValueError(f'unknown calibration {self.kind!r}')


def fit(pairs: Iterable[Tuple[float, float, float]], kind: str, *, role: str,
        positive_everywhere: bool = False) -> Calibration:
    """Fit weighted least squares from (prediction_m, GT_m, weight) training pixels.

    All weights must be positive; caller may use per-image-normalized weights to
    avoid domination by densely labelled images. The fitted coefficients are
    fixed before validation/test. For a metric benchmark, the optional nonnegative
    inverse-depth intercept keeps a monotone calibration positive at any distance.
    """
    if role != 'train':
        raise ValueError('calibration fitting is restricted to training data')
    if kind not in ('scalar_depth', 'affine_inverse_depth'):
        raise ValueError(f'unknown calibration {kind!r}')
    sw = sx = sy = sxx = sxy = 0.0
    n = 0
    xmin, xmax = math.inf, -math.inf
    for pred, gt, weight in pairs:
        if not all(math.isfinite(v) and v > 0 for v in (pred, gt, weight)):
            raise ValueError('training pixels and weights must be finite and positive')
        x, y = (pred, gt) if kind == 'scalar_depth' else (1.0 / pred, 1.0 / gt)
        sw += weight
        sx += weight * x
        sy += weight * y
        sxx += weight * x * x
        sxy += weight * x * y
        xmin, xmax = min(xmin, x), max(xmax, x)
        n += 1
    if n == 0 or not all(math.isfinite(v) for v in (sw, sx, sy, sxx, sxy)):
        raise ValueError('no usable training pixels or non-finite sufficient statistics')
    if kind == 'scalar_depth':
        a, b = sxy / sxx, 0.0
    else:
        denom = sxx - sx * sx / sw
        degenerate = denom <= 1e-12 * max(sxx, 1e-300)
        if degenerate and not positive_everywhere:
            raise ValueError('inverse-depth calibration is degenerate')
        a = (sxy - sx * sy / sw) / denom if not degenerate else 0.
        b = (sy - a * sx) / sw
        if positive_everywhere and (a < 1e-8 or b < 0.):
            floor = 1e-8
            # A convex least-squares fit over a >= floor, b >= 0 reaches one of
            # these two boundaries when the unconstrained solution is infeasible.
            limits = [(max(floor, sxy / sxx), 0.), (floor, max(0., (sy - floor * sx) / sw))]
            a, b = min(limits, key=lambda p: p[0] ** 2 * sxx + 2 * p[0] * p[1] * sx + p[1] ** 2 * sw
                       - 2 * p[0] * sxy - 2 * p[1] * sy)
        if min(a * xmin + b, a * xmax + b) <= 0:
            raise ValueError('fitted inverse depth is nonpositive within the training range')
    if not math.isfinite(a) or not math.isfinite(b) or (kind == 'scalar_depth' and a <= 0):
        raise ValueError('invalid fitted calibration')
    return Calibration(kind, a, b, n, sw, positive_everywhere=positive_everywhere)
