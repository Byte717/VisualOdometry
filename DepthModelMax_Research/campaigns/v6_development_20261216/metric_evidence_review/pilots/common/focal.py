"""Focal-length conventions. MoGe convention: focal normalised by half the image diagonal (resolution independent):
    f_norm = f_px / (0.5 * sqrt(w^2 + h^2)).
Pixel-centred principal point is assumed by MoGe; calibrators that estimate a principal point are not used for it here.
"""
from __future__ import annotations

import math


def norm_from_px(f_px, h, w):
    return float(f_px) / (0.5 * math.hypot(w, h))


def px_from_norm(f_norm, h, w):
    return float(f_norm) * 0.5 * math.hypot(w, h)


def rescale_px(f_px, old_hw, new_hw):
    """Pixel focal after an isotropic-in-effect resize (uses the mean of the two axis scales; anisotropy from integer rounding is reported by `aniso`)."""
    sx, sy = new_hw[1] / old_hw[1], new_hw[0] / old_hw[0]
    return float(f_px) * 0.5 * (sx + sy)


def aniso(old_hw, new_hw):
    sx, sy = new_hw[1] / old_hw[1], new_hw[0] / old_hw[0]
    return abs(sx / sy - 1.0)


def hfov_deg(f_px, w):
    return math.degrees(2 * math.atan(w / (2 * f_px)))


def log_focal_error(f_est_norm, f_true_norm):
    """delta = log f_est - log f_true (EVALUATION: f_true is the dataset's intrinsics)."""
    return math.log(f_est_norm) - math.log(f_true_norm)
