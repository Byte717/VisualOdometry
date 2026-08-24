"""Infer a dense metric depth map with the model trained by ``train.py``.

The trained network predicts M(image, distance): a per-pixel compatibility
probability for a queried distance.  This module queries that function over a
distance grid and recovers the continuous peak using the Gaussian interpolation
from the project formulation.

Change the settings below, then run:
    python3 test.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Settings -- change these and run: python3 test.py
# ---------------------------------------------------------------------------
IMAGE_PATH = PROJECT_ROOT / "test3.jpg"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints_small_sigma01" / "model_best.pt"
OUTPUT_PATH = PROJECT_ROOT / "test3_depth.png"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VISUAL_MIN_DEPTH_METERS = 0.1
VISUAL_MAX_DEPTH_METERS = 10.0
VISUAL_LOW_PERCENTILE = 2.0
VISUAL_HIGH_PERCENTILE = 98.0

# None uses the Gaussian sigma stored in the checkpoint (currently 0.25 m).
# Smaller values query more distances and take longer.
QUERY_SPACING: float | None = 0.1

from beastTrain.train import SmallDepthProbabilityModel  # noqa: E402


def distance_grid(
    minimum: float,
    maximum: float,
    spacing: float,
) -> torch.Tensor:
    """Return a sorted grid including both end points."""
    if not 0.0 <= minimum < maximum:
        raise ValueError("minimum must be non-negative and less than maximum")
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")

    # linspace avoids a short final interval when the range is not exactly
    # divisible by the requested spacing.
    interval_count = max(2, math.ceil((maximum - minimum) / spacing))
    return torch.linspace(minimum, maximum, interval_count + 1)


class DenseDepthEstimator(nn.Module):
    """Convert distance-conditioned probabilities into metric pixel depths."""

    def __init__(
        self,
        probability_model: SmallDepthProbabilityModel,
        distances: Sequence[float] | torch.Tensor,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        if eps <= 0.0:
            raise ValueError("eps must be positive")

        distance_tensor = torch.as_tensor(distances, dtype=torch.float32)
        if distance_tensor.ndim != 1 or distance_tensor.numel() < 3:
            raise ValueError("distances must contain at least three values")
        distance_tensor = distance_tensor.sort().values
        if not bool(torch.isfinite(distance_tensor).all()):
            raise ValueError("distances must all be finite")
        if bool((distance_tensor[1:] <= distance_tensor[:-1]).any()):
            raise ValueError("distances must be unique")

        self.probability_model = probability_model
        self.eps = eps
        self.register_buffer("distances", distance_tensor)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return metric depths with shape ``(B, H, W)``.

        Args:
            image: RGB float tensor with shape ``(B, 3, H, W)`` and values in
                the range [0, 1].
        """
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image must have shape (B, 3, H, W)")
        if not image.is_floating_point():
            raise TypeError("image must be a floating-point tensor")

        batch_size = image.shape[0]
        probabilities = torch.stack(
            [
                torch.sigmoid(
                    self.probability_model(
                        image,
                        distance.reshape(1, 1).expand(batch_size, 1),
                    )
                ).squeeze(1)
                for distance in self.distances
            ],
            dim=0,
        )  # (D, B, H, W)

        distance_count = probabilities.shape[0]
        peak_index = probabilities.argmax(dim=0).clamp(1, distance_count - 2)
        left_index = peak_index - 1
        right_index = peak_index + 1

        probability_left = probabilities.gather(
            0, left_index.unsqueeze(0)
        ).squeeze(0)
        probability_center = probabilities.gather(
            0, peak_index.unsqueeze(0)
        ).squeeze(0)
        probability_right = probabilities.gather(
            0, right_index.unsqueeze(0)
        ).squeeze(0)

        use_left_interval = probability_left >= probability_right

        distance_left = self.distances[left_index]
        distance_center = self.distances[peak_index]
        distance_right = self.distances[right_index]

        lower_distance = torch.where(
            use_left_interval, distance_left, distance_center
        )
        upper_distance = torch.where(
            use_left_interval, distance_center, distance_right
        )
        lower_probability = torch.where(
            use_left_interval, probability_left, probability_center
        ).clamp(self.eps, 1.0)
        upper_probability = torch.where(
            use_left_interval, probability_center, probability_right
        ).clamp(self.eps, 1.0)

        lower_offset = torch.sqrt(-2.0 * torch.log(lower_probability))
        upper_offset = torch.sqrt(-2.0 * torch.log(upper_probability))
        depth = lower_distance + (
            (upper_distance - lower_distance)
            * lower_offset
            / (lower_offset + upper_offset).clamp_min(self.eps)
        )
        return depth.clamp(self.distances[0], self.distances[-1])


def load_estimator(
    checkpoint_path: str | Path = CHECKPOINT_PATH,
    device: str | torch.device | None = None,
    query_spacing: float | None = None,
) -> DenseDepthEstimator:
    """Load trained weights and return an inference-ready estimator."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    selected_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    inference_config = checkpoint.get("inference_config", {})
    depth_max = float(inference_config.get("depth_max_meters", 10.0))
    gaussian_sigma = float(
        inference_config.get("gaussian_sigma_meters", 0.01)
    )
    fourier_features = int(
        inference_config.get("distance_fourier_features", 8)
    )

    model = SmallDepthProbabilityModel(
        depth_max_meters=depth_max,
        distance_fourier_features=fourier_features,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    spacing = gaussian_sigma if query_spacing is None else query_spacing
    distances = distance_grid(0.1, depth_max, spacing)
    estimator = DenseDepthEstimator(model, distances)
    estimator.to(selected_device)
    estimator.eval()
    return estimator


def image_to_tensor(image: str | Path | Image.Image | np.ndarray) -> torch.Tensor:
    """Convert one RGB image to a normalized ``(1, 3, H, W)`` tensor."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as image_file:
            array = np.asarray(image_file.convert("RGB"), dtype=np.uint8).copy()
    elif isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    elif isinstance(image, np.ndarray):
        array = image
        if array.ndim != 3 or array.shape[2] not in (3, 4):
            raise ValueError("NumPy image must have shape (H, W, 3) or (H, W, 4)")
        array = array[:, :, :3]
    else:
        raise TypeError("image must be a path, PIL image, or NumPy array")

    if array.dtype == np.uint8:
        tensor = torch.from_numpy(np.ascontiguousarray(array)).float().div_(255.0)
    else:
        tensor = torch.from_numpy(np.ascontiguousarray(array)).float()
        if tensor.numel() and float(tensor.max()) > 1.0:
            tensor = tensor / 255.0
    return tensor.permute(2, 0, 1).unsqueeze(0)


def estimate_depth(
    image: torch.Tensor | str | Path | Image.Image | np.ndarray,
    estimator: DenseDepthEstimator | None = None,
    checkpoint_path: str | Path = CHECKPOINT_PATH,
    device: str | torch.device | None = None,
    query_spacing: float | None = None,
) -> torch.Tensor:
    """Estimate per-pixel distances for a tensor or a single image.

    Tensor inputs retain their batch dimension and produce ``(B, H, W)``.
    A path, PIL image, or NumPy image produces one ``(H, W)`` CPU tensor.
    """
    single_image = not isinstance(image, torch.Tensor)
    image_tensor = image_to_tensor(image) if single_image else image
    if estimator is None:
        estimator = load_estimator(checkpoint_path, device, query_spacing)

    model_device = next(estimator.parameters()).device
    image_tensor = image_tensor.to(device=model_device, dtype=torch.float32)
    with torch.inference_mode():
        depths = estimator(image_tensor)
    depths = depths.detach().cpu()
    return depths[0] if single_image else depths


def save_depth_image(depth: torch.Tensor, output_path: Path) -> None:
    """Save inverse depth (1/depth): near is bright and far is dark."""
    depth_array = np.clip(
        depth.numpy(), VISUAL_MIN_DEPTH_METERS, VISUAL_MAX_DEPTH_METERS
    )
    inverse_depth = 1.0 / depth_array
    inverse_min, inverse_max = np.percentile(
        inverse_depth,
        (VISUAL_LOW_PERCENTILE, VISUAL_HIGH_PERCENTILE),
    )
    normalized = np.clip(
        (inverse_depth - inverse_min) / max(inverse_max - inverse_min, 1e-7),
        0.0,
        1.0,
    )
    grayscale = (normalized * 255.0).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grayscale, mode="L").save(output_path)


def main() -> None:
    depth = estimate_depth(
        IMAGE_PATH,
        checkpoint_path=CHECKPOINT_PATH,
        device=DEVICE,
        query_spacing=QUERY_SPACING,
    )
    save_depth_image(depth, OUTPUT_PATH)
    print(
        f"Saved {tuple(depth.shape)} inverse-depth image to {OUTPUT_PATH} "
        f"(min={depth.min().item():.3f} m, "
        f"max={depth.max().item():.3f} m)"
    )


if __name__ == "__main__":
    main()
