"""Target-map creation and probability-to-depth decoding endpoints."""

from __future__ import annotations

import torch
import cv2
import numpy as np


def getDists(
    image: np.ndarray,
    depth: np.ndarray,
    dmin: float = 0.5,
    dmax: float = 10.0,
) -> list[tuple[np.ndarray, float]] | None:
    """Build one ``min(n / d, d / n)`` target map per detected image corner."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(gray, 50, 0.01, 16)
    if corners is None:
        return None
    clipped_depth = np.clip(depth.astype(np.float32), dmin, dmax)
    targets = []
    for corner in corners:
        x, y = map(int, corner.ravel())
        distance = float(clipped_depth[y, x])
        targets.append(
            (np.minimum(clipped_depth / distance, distance / clipped_depth), distance)
        )
    return targets


def probabilitiesToDepth(
    probability_maps: torch.Tensor,
    distances: torch.Tensor,
    step: float = 0.05,
) -> torch.Tensor:
    """Recover depth by fitting each pixel to the ratio curve across all queries."""
    candidates = torch.arange(
        distances[0].item(),
        distances[-1].item() + step / 2,
        step,
        device=distances.device,
    )
    ideal = torch.minimum(
        candidates[None] / distances[:, None],
        distances[:, None] / candidates[None],
    )
    batch, distance_count, height, width = probability_maps.shape
    probabilities = probability_maps.permute(0, 2, 3, 1).reshape(
        -1, distance_count
    )
    best = (2 * probabilities @ ideal - (ideal ** 2).sum(0)).argmax(1)
    return candidates[best].view(batch, height, width)


def main(argc: int, *argv: str) -> int:
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
