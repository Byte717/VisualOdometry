from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from beastTrain.test import DEVICE, CHECKPOINT_PATH, QUERY_SPACING, image_to_tensor, load_estimator


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_PATH = PROJECT_ROOT / "test1.jpg"
OUTPUT_PATH = PROJECT_ROOT / "test1_probability_curves.png"
SAMPLE_PIXELS = (
    (0.20, 0.25),
    (0.50, 0.25),
    (0.80, 0.25),
    (0.30, 0.65),
    (0.70, 0.65),
)


def probability_sweep(image: torch.Tensor, estimator) -> torch.Tensor:
    batch_size = image.shape[0]
    return torch.stack(
        [
            estimator.probability_model(
                image,
                distance.reshape(1, 1).expand(batch_size, 1),
            ).squeeze(1)
            for distance in estimator.distances
        ],
        dim=0,
    )


def fit_gaussian(dl: float, pl: float, dr: float, pr: float, eps: float = 1e-7) -> tuple[float, float]:
    pl = max(eps, min(1.0, pl))
    pr = max(eps, min(1.0, pr))

    al = math.sqrt(-2.0 * math.log(pl))
    ar = math.sqrt(-2.0 * math.log(pr))

    denom = max(al + ar, eps)
    mu = (((dr - dl) * al) / denom) + dl
    sigma = (dr - dl) / denom
    return mu, sigma


def fit_pixel_curve(distances: np.ndarray, probabilities: np.ndarray, eps: float = 1e-7) -> tuple[float, float]:
    count = len(distances)
    peak_idx = int(np.argmax(probabilities))
    peak_idx = max(1, min(peak_idx, count - 2))

    p_left = float(probabilities[peak_idx - 1])
    p_center = float(probabilities[peak_idx])
    p_right = float(probabilities[peak_idx + 1])

    d_left = float(distances[peak_idx - 1])
    d_center = float(distances[peak_idx])
    d_right = float(distances[peak_idx + 1])

    if p_left >= p_right:
        dl, pl = d_left, p_left
        dr, pr = d_center, p_center
    else:
        dl, pl = d_center, p_center
        dr, pr = d_right, p_right

    return fit_gaussian(dl, pl, dr, pr, eps)


def save_probability_plot(image: torch.Tensor, estimator, output_path: Path) -> None:
    device = next(estimator.probability_model.parameters()).device
    image = image.to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        probs = probability_sweep(image, estimator)

    probs = probs[:, 0].detach().cpu().numpy()
    distances = estimator.distances.detach().cpu().numpy()

    height, width = probs.shape[1:]

    plt.figure(figsize=(14, 8))

    for x_frac, y_frac in SAMPLE_PIXELS:
        x = int(x_frac * (width - 1))
        y = int(y_frac * (height - 1))

        pixel_probs = probs[:, y, x]

        line, = plt.plot(
            distances,
            pixel_probs,
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=f"({x},{y}) samples",
        )

        mu, sigma = fit_pixel_curve(distances, pixel_probs)

        fit_distances = np.linspace(distances[0], distances[-1], 1000)
        fit_probs = np.exp(-((fit_distances - mu) ** 2) / (2.0 * sigma * sigma))

        # plt.plot(
        #     fit_distances,
        #     fit_probs,
        #     "--",
        #     color=line.get_color(),
        #     linewidth=2,
        #     label=f"({x},{y}) fit μ={mu:.3f} σ={sigma:.3f}",
        # )

        print(
            f"Pixel ({x},{y}) | mu={mu:.4f} m | sigma={sigma:.4f} m | sample_peak={distances[np.argmax(pixel_probs)]:.4f} m"
        )

    plt.xlabel("Distance d (meters)")
    plt.ylabel("Probability")
    plt.title("Probability Curves for Sample Pixels")
    plt.xlim(distances[0], distances[-1])
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()

    print(f"Saved plot to {output_path}")


def main() -> None:
    estimator = load_estimator(
        checkpoint_path=CHECKPOINT_PATH,
        device=DEVICE,
        query_spacing=QUERY_SPACING,
    )
    image = image_to_tensor(IMAGE_PATH)
    save_probability_plot(image, estimator, OUTPUT_PATH)


if __name__ == "__main__":
    main()