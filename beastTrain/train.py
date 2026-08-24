from __future__ import annotations

import csv
import hashlib
import math
import multiprocessing as mp
import sys
import time
import traceback
from datetime import datetime, timedelta
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Empty, Full
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parent
ARCHIVE_ROOT = PROJECT_ROOT / "archive" / "nyu_data"
CSV_PATH = ARCHIVE_ROOT / "data" / "nyu2_train.csv"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints_small_sigma01"
CACHE_DIR = ARCHIVE_ROOT / "processed_cache"
CACHE_VERSION = "native-size-v1"

# ---------------------------------------------------------------------------
# Training settings
# ---------------------------------------------------------------------------
EPOCHS = 10
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 1.0
VALIDATION_FRACTION = 0.05
SEED = 42
DEPTH_MIN_METERS = 1.0
DEPTH_MAX_METERS = 10.0
GAUSSIAN_SIGMA_METERS = 0.1
QUERY_DISTANCES_PER_IMAGE = 8
POSITIVE_TARGET_WEIGHT = 4.0
STATUS_INTERVAL = 20
DEVICE = "auto"
MAX_TRAIN_SAMPLES = None
MAX_VALIDATION_SAMPLES = None

# ---------------------------------------------------------------------------
# Quick proof-of-life configuration: ~0.50M parameters.
# Scale these back up once the probability curves show clear learning.
# ---------------------------------------------------------------------------
MODEL_WIDTH = 24
MODEL_DEPTHS = (1, 2, 4)
MODEL_BASIS_RANK = 32
MODEL_DECODER_DIM = 48
MODEL_DETAIL_DIM = 12
MODEL_ATTENTION_BLOCKS = 0
MODEL_ATTENTION_HEADS = 4
DISTANCE_FOURIER_FEATURES = 6
DISTANCE_BASIS_HIDDEN = 80
BUILD_TAG = "depth-prob-tiny-501k-1to10m-timestamps-v4"


@dataclass(frozen=True)
class TrainConfig:
    archive_root: str
    csv_path: str
    checkpoint_dir: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    validation_fraction: float
    seed: int
    depth_min_meters: float
    depth_max_meters: float
    gaussian_sigma_meters: float
    query_distances_per_image: int
    positive_target_weight: float
    status_interval: int
    device: str
    max_train_samples: int | None
    max_validation_samples: int | None
    cache_dir: str
    model_width: int
    model_depths: tuple[int, int, int]
    model_basis_rank: int
    model_decoder_dim: int
    model_detail_dim: int
    model_attention_blocks: int
    model_attention_heads: int
    distance_fourier_features: int
    distance_basis_hidden: int


# =============================================================================
# Data
# =============================================================================

def read_csv_rows(csv_path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row or len(row) < 2:
                continue
            image_path, depth_path = row[0].strip(), row[1].strip()
            if image_path and depth_path:
                rows.append((image_path, depth_path))
    if not rows:
        raise ValueError(f"No image/depth pairs found in {csv_path}")
    return rows


def resolve_archive_path(archive_root: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    candidates = (
        archive_root / path,
        PROJECT_ROOT / path,
        archive_root.parent / path,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


class NYUDepthDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        rows: Sequence[tuple[str, str]],
        archive_root: Path,
        depth_max_meters: float,
        cache_dir: Path,
    ) -> None:
        self.rows = list(rows)
        self.archive_root = archive_root
        self.depth_max_meters = depth_max_meters
        self.cache_dir = cache_dir

    def __len__(self) -> int:
        return len(self.rows)

    def cache_path(self, index: int) -> Path:
        image_name, depth_name = self.rows[index]
        cache_key = "|".join(
            (
                CACHE_VERSION,
                str(self.depth_max_meters),
                image_name,
                depth_name,
            )
        )
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.npz"

    def _process_sample(self, index: int) -> tuple[np.ndarray, np.ndarray, float]:
        image_name, depth_name = self.rows[index]
        image_path = resolve_archive_path(self.archive_root, image_name)
        depth_path = resolve_archive_path(self.archive_root, depth_name)

        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
            image_array = np.asarray(image, dtype=np.uint8).copy()

        with Image.open(depth_path) as depth_file:
            depth = depth_file.copy()
            if depth.size != image.size:
                depth = depth.resize(image.size, Image.Resampling.BILINEAR)
            depth_array = np.asarray(depth).copy()

        if depth_array.dtype == np.uint16 or depth_array.max(initial=0) > 255:
            depth_multiplier = 1.0 / 1000.0
        else:
            depth_multiplier = self.depth_max_meters / 255.0
        return image_array, depth_array, depth_multiplier

    def _load_or_create_cache(self, index: int) -> tuple[np.ndarray, np.ndarray, float]:
        cache_path = self.cache_path(index)
        if cache_path.is_file():
            with np.load(cache_path) as cached:
                return (
                    cached["image"],
                    cached["depth"],
                    float(cached["depth_multiplier"]),
                )

        image_array, depth_array, depth_multiplier = self._process_sample(index)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary_path,
            image=image_array,
            depth=depth_array,
            depth_multiplier=np.asarray(depth_multiplier, dtype=np.float32),
        )
        temporary_path.replace(cache_path)
        return image_array, depth_array, depth_multiplier

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_array, depth_array, depth_multiplier = self._load_or_create_cache(index)
        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        ).float() / 255.0
        depth_meters = depth_array.astype(np.float32) * depth_multiplier
        return image_tensor, torch.from_numpy(depth_meters.copy())


def pad_variable_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_height = max(image.shape[-2] for image, _ in batch)
    max_width = max(image.shape[-1] for image, _ in batch)
    batch_size = len(batch)

    images = torch.zeros(batch_size, 3, max_height, max_width, dtype=torch.float32)
    depths = torch.zeros(batch_size, max_height, max_width, dtype=torch.float32)
    spatial_valid = torch.zeros(batch_size, max_height, max_width, dtype=torch.bool)

    for batch_index, (image, depth) in enumerate(batch):
        height, width = image.shape[-2:]
        images[batch_index, :, :height, :width] = image
        depths[batch_index, :height, :width] = depth
        spatial_valid[batch_index, :height, :width] = True

    return images, depths, spatial_valid


def warm_dataset_cache(dataset: NYUDepthDataset, label: str) -> None:
    missing_indices = [
        index for index in range(len(dataset)) if not dataset.cache_path(index).is_file()
    ]
    if not missing_indices:
        print(
            f"All processed {label} samples are already cached; skipping warm-up.",
            flush=True,
        )
        return

    print(f"Processing {len(missing_indices)} uncached {label} samples...", flush=True)
    for position, index in enumerate(missing_indices, start=1):
        dataset[index]
        if position == 1 or position % 100 == 0 or position == len(missing_indices):
            print(
                f"{label.capitalize()} cache: {position}/{len(missing_indices)} "
                "new samples processed",
                flush=True,
            )


# =============================================================================
# Query sampling and targets
# =============================================================================

def sample_query_distances(
    depths: torch.Tensor,
    valid_pixels: torch.Tensor,
    queries_per_image: int,
    depth_min_meters: float,
    depth_max_meters: float,
    sigma: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Half near real pixel depths, half stratified global negatives."""
    if queries_per_image < 1:
        raise ValueError("queries_per_image must be positive")

    near_count = queries_per_image // 2
    global_count = queries_per_image - near_count
    result: list[torch.Tensor] = []

    for i in range(depths.shape[0]):
        valid_depths = depths[i][valid_pixels[i]]

        # A sample can legitimately contain no pixels inside the configured
        # training interval (for example, all valid NYU depths are < 1 m).
        # Training/validation filters those samples before computing a loss.
        # For deterministic validation-query precomputation, fall back to a
        # fully global query set so the returned tuple stays index-aligned with
        # the dataset.
        image_near_count = near_count if valid_depths.numel() else 0
        image_global_count = queries_per_image - image_near_count

        parts: list[torch.Tensor] = []
        if image_near_count:
            idx = torch.randint(
                0,
                valid_depths.numel(),
                (image_near_count,),
                device=depths.device,
                generator=generator,
            )
            near = valid_depths[idx] + torch.randn(
                image_near_count,
                device=depths.device,
                generator=generator,
            ) * sigma
            parts.append(near.clamp(depth_min_meters, depth_max_meters))

        if image_global_count:
            edges = torch.linspace(
                depth_min_meters,
                depth_max_meters,
                image_global_count + 1,
                device=depths.device,
            )
            low, high = edges[:-1], edges[1:]
            global_queries = low + torch.rand(
                image_global_count,
                device=depths.device,
                generator=generator,
            ) * (high - low)
            parts.append(global_queries)

        queries = torch.cat(parts)
        order = torch.randperm(
            queries_per_image,
            device=depths.device,
            generator=generator,
        )
        result.append(queries[order])

    return torch.stack(result)  # (B, Q)


def gaussian_probability_targets(
    depths: torch.Tensor,
    query_distances: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Gaussian compatibility targets with shape (B, Q, H, W)."""
    if depths.ndim != 3:
        raise ValueError("depths must have shape (B, H, W)")
    if query_distances.ndim != 2 or query_distances.shape[0] != depths.shape[0]:
        raise ValueError("query_distances must have shape (B, Q)")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")

    difference = depths[:, None] - query_distances[:, :, None, None]
    targets = torch.exp(-(difference * difference) / (2.0 * sigma * sigma))

    # BCEWithLogits is stable, but an exact target of 1 has its optimum at
    # +infinity in logit space. Keeping the target microscopically below 1
    # preserves the intended Gaussian while giving the optimizer a finite goal.
    return targets.clamp(max=1.0 - 1e-4)


def gaussian_probability_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_pixels: torch.Tensor,
    positive_target_weight: float,
) -> torch.Tensor:
    """Target-weighted BCEWithLogits over valid pixels only."""
    if logits.shape != targets.shape or logits.ndim != 4:
        raise ValueError("logits and targets must both have shape (B, Q, H, W)")
    if valid_pixels.shape != logits.shape[:1] + logits.shape[2:]:
        raise ValueError("valid_pixels must have shape (B, H, W)")

    mask = valid_pixels[:, None].expand_as(logits)
    if not bool(mask.any()):
        raise ValueError("A query batch contains no valid depth pixels")

    safe_targets = torch.where(mask, targets, torch.zeros_like(targets))
    pixel_loss = F.binary_cross_entropy_with_logits(
        logits,
        safe_targets,
        reduction="none",
    )
    weights = 1.0 + positive_target_weight * safe_targets
    return (pixel_loss[mask] * weights[mask]).sum() / weights[mask].sum().clamp_min(1.0)


def probability_metric_sums(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_pixels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = valid_pixels[:, None].expand_as(logits)
    probabilities = torch.sigmoid(logits)
    count = mask.sum()
    return (
        torch.abs(probabilities - targets)[mask].sum(),
        probabilities[mask].sum(),
        targets[mask].sum(),
        count,
    )


def precompute_validation_queries(
    dataset: NYUDepthDataset,
    queries_per_image: int,
    depth_min_meters: float,
    depth_max_meters: float,
    sigma: float,
    seed: int,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    queries: list[torch.Tensor] = []
    for index in range(len(dataset)):
        _, depth = dataset[index]
        valid = (
            torch.isfinite(depth)
            & (depth > 0)
            & (depth >= depth_min_meters)
            & (depth <= depth_max_meters)
        )
        sampled = sample_query_distances(
            depth.unsqueeze(0),
            valid.unsqueeze(0),
            queries_per_image,
            depth_min_meters,
            depth_max_meters,
            sigma,
            generator,
        )
        queries.append(sampled[0])
    return tuple(queries)


# =============================================================================
# Model
# =============================================================================

class LayerNorm2d(nn.Module):
    """LayerNorm over channels of an NCHW tensor."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        variance = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(variance + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    """Depthwise 7x7 + pointwise MLP + layer-scaled residual."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 1e-6,
    ) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.depthwise = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.expand = nn.Conv2d(dim, hidden, 1)
        self.project = nn.Conv2d(hidden, dim, 1)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.project(F.gelu(self.expand(self.norm(self.depthwise(x)))))
        return residual + self.gamma[:, None, None] * x


class GlobalAttnBlock(nn.Module):
    """Global attention at the coarsest /16 grid only."""

    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("attention dim must be divisible by number of heads")
        self.position = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.position(x)
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        normalized = self.norm1(tokens)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        tokens = tokens + attended
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


class DistanceBasis(nn.Module):
    """Turn each distance into K learned basis weights plus one bias."""

    def __init__(
        self,
        basis_rank: int,
        d_min: float,
        d_max: float,
        n_freq: int = 8,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        if not 0.0 < d_min < d_max:
            raise ValueError("Require 0 < d_min < d_max")
        if n_freq < 1 or basis_rank < 1:
            raise ValueError("n_freq and basis_rank must be positive")

        self.register_buffer("log_min", torch.tensor(math.log(d_min)))
        self.register_buffer("log_max", torch.tensor(math.log(d_max)))
        self.register_buffer(
            "frequencies",
            (2.0 ** torch.arange(n_freq, dtype=torch.float32)) * math.pi,
        )
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_freq + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, basis_rank + 1),
        )

    def forward(self, distance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        distance = distance.clamp_min(torch.exp(self.log_min))
        t = (torch.log(distance) - self.log_min) / (self.log_max - self.log_min)
        t = 2.0 * t - 1.0
        angles = t[..., None] * self.frequencies
        features = torch.cat(
            (t[..., None], torch.sin(angles), torch.cos(angles)),
            dim=-1,
        )
        output = self.mlp(features)
        return output[..., :-1], output[..., -1]


class DepthProbField(nn.Module):
    """Encode image once, then query arbitrary distances with a dot product.

    encode(F) -> coefficient field C with shape (B, K, H, W)
    logit M(F,d)[u,v] = <C[u,v], psi(d)> + b(d)

    The expensive image path is independent of d. A whole (B,Q) batch of
    distance queries therefore reuses the exact same encoded image features.
    """

    def __init__(
        self,
        in_ch: int = 3,
        width: int = 32,
        depths: tuple[int, int, int] = (2, 2, 8),
        basis_rank: int = 64,
        decoder_dim: int = 64,
        detail_dim: int = 16,
        n_attention: int = 2,
        attention_heads: int = 4,
        d_min: float = 0.1,
        d_max: float = 10.0,
        n_freq: int = 8,
        basis_hidden: int = 128,
    ) -> None:
        super().__init__()
        if len(depths) != 3 or any(value < 1 for value in depths):
            raise ValueError("depths must contain three positive stage depths")

        dims = (width, width * 2, width * 4)
        self.d_min = d_min
        self.d_max = d_max
        self.basis_rank = basis_rank

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, dims[0], 4, stride=4),
            LayerNorm2d(dims[0]),
        )
        self.stage1 = nn.Sequential(
            *[ConvNeXtBlock(dims[0]) for _ in range(depths[0])]
        )
        self.down1 = nn.Sequential(
            LayerNorm2d(dims[0]),
            nn.Conv2d(dims[0], dims[1], 2, stride=2),
        )
        self.stage2 = nn.Sequential(
            *[ConvNeXtBlock(dims[1]) for _ in range(depths[1])]
        )
        self.down2 = nn.Sequential(
            LayerNorm2d(dims[1]),
            nn.Conv2d(dims[1], dims[2], 2, stride=2),
        )
        self.stage3 = nn.Sequential(
            *[ConvNeXtBlock(dims[2]) for _ in range(depths[2])]
        )
        self.global_context = nn.Sequential(
            *[
                GlobalAttnBlock(dims[2], attention_heads)
                for _ in range(n_attention)
            ]
        )

        self.lateral1 = nn.Conv2d(dims[0], decoder_dim, 1)
        self.lateral2 = nn.Conv2d(dims[1], decoder_dim, 1)
        self.lateral3 = nn.Conv2d(dims[2], decoder_dim, 1)
        self.fuse2 = ConvNeXtBlock(decoder_dim)
        self.fuse1 = ConvNeXtBlock(decoder_dim)

        self.detail = nn.Sequential(
            nn.Conv2d(in_ch, detail_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(detail_dim, detail_dim, 3, padding=1),
        )
        self.coefficient_head = nn.Sequential(
            nn.Conv2d(decoder_dim + detail_dim, decoder_dim, 3, padding=1),
            nn.GELU(),
            ConvNeXtBlock(decoder_dim),
            LayerNorm2d(decoder_dim),
            nn.Conv2d(decoder_dim, basis_rank, 1),
        )

        self.distance_basis = DistanceBasis(
            basis_rank,
            d_min,
            d_max,
            n_freq,
            basis_hidden,
        )

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image must have shape (B, 3, H, W)")

        _, _, height, width = image.shape
        pad_height, pad_width = (-height) % 16, (-width) % 16
        x = (
            F.pad(image, (0, pad_width, 0, pad_height), mode="replicate")
            if (pad_height or pad_width)
            else image
        )

        detail = self.detail(x)
        x1 = self.stage1(self.stem(x))
        x2 = self.stage2(self.down1(x1))
        x3 = self.global_context(self.stage3(self.down2(x2)))

        p3 = self.lateral3(x3)
        p2 = self.fuse2(
            self.lateral2(x2)
            + F.interpolate(p3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.fuse1(
            self.lateral1(x1)
            + F.interpolate(p2, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        )
        full = F.interpolate(
            p1,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        coefficients = self.coefficient_head(torch.cat((full, detail), dim=1))
        return coefficients[:, :, :height, :width]

    def query(
        self,
        coefficients: torch.Tensor,
        distance: torch.Tensor | float,
        logits: bool = False,
    ) -> torch.Tensor:
        """Return (B,Q,H,W) for d shaped scalar, (Q,), or (B,Q)."""
        distance = torch.as_tensor(
            distance,
            dtype=coefficients.dtype,
            device=coefficients.device,
        )
        if distance.ndim == 0:
            distance = distance.view(1)

        weights, bias = self.distance_basis(distance)
        if distance.ndim == 1:
            values = torch.einsum("bkhw,qk->bqhw", coefficients, weights)
            values = values + bias.view(1, -1, 1, 1)
        elif distance.ndim == 2:
            if distance.shape[0] != coefficients.shape[0]:
                raise ValueError("(B,Q) distances must match coefficient batch size")
            values = torch.einsum("bkhw,bqk->bqhw", coefficients, weights)
            values = values + bias[:, :, None, None]
        else:
            raise ValueError("distance must be scalar, (Q,), or (B,Q)")

        return values if logits else torch.sigmoid(values)

    def forward(
        self,
        image: torch.Tensor,
        distance: torch.Tensor | float,
        logits: bool = False,
    ) -> torch.Tensor:
        return self.query(self.encode(image), distance, logits=logits)


# Backwards-friendly name for code that imports the old model symbol.
class SmallDepthProbabilityModel(DepthProbField):
    def __init__(
        self,
        depth_max_meters: float,
        distance_fourier_features: int,
        *,
        depth_min_meters: float = DEPTH_MIN_METERS,
        width: int = MODEL_WIDTH,
        depths: tuple[int, int, int] = MODEL_DEPTHS,
        basis_rank: int = MODEL_BASIS_RANK,
        decoder_dim: int = MODEL_DECODER_DIM,
        detail_dim: int = MODEL_DETAIL_DIM,
        n_attention: int = MODEL_ATTENTION_BLOCKS,
        attention_heads: int = MODEL_ATTENTION_HEADS,
        basis_hidden: int = DISTANCE_BASIS_HIDDEN,
    ) -> None:
        super().__init__(
            width=width,
            depths=depths,
            basis_rank=basis_rank,
            decoder_dim=decoder_dim,
            detail_dim=detail_dim,
            n_attention=n_attention,
            attention_heads=attention_heads,
            d_min=depth_min_meters,
            d_max=depth_max_meters,
            n_freq=distance_fourier_features,
            basis_hidden=basis_hidden,
        )
        self.depth_min_meters = depth_min_meters
        self.depth_max_meters = depth_max_meters
        self.distance_fourier_features = distance_fourier_features


# =============================================================================
# Detached Gaussian peak interpolation for metrics/inference only
# =============================================================================

@torch.no_grad()
def interpolate_peak(
    distances: torch.Tensor,
    probabilities: torch.Tensor,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the user's two-point Gaussian interpolation without gradients.

    distances: sorted (Q,)
    probabilities: (B,Q,H,W)
    returns: estimated distance (B,H,W), peak probability (B,H,W)
    """
    if distances.ndim != 1 or distances.numel() < 3:
        raise ValueError("distances must be a sorted 1D tensor with at least 3 values")
    if probabilities.ndim != 4 or probabilities.shape[1] != distances.numel():
        raise ValueError("probabilities must have shape (B,Q,H,W)")

    count = distances.numel()
    p = probabilities.clamp(eps, 1.0 - eps)
    raw_index = probabilities.argmax(dim=1, keepdim=True)

    # Interior peaks use the Gaussian interpolation. Endpoint peaks represent
    # an out-of-grid maximum, so keep the endpoint rather than inventing an
    # interior peak by clamping the argmax itself.
    endpoint_low = raw_index == 0
    endpoint_high = raw_index == count - 1
    index = raw_index.clamp(1, count - 2)

    grid = distances.to(probabilities).view(1, count, 1, 1).expand_as(p)
    p_minus = p.gather(1, index - 1)
    p_center = p.gather(1, index)
    p_plus = p.gather(1, index + 1)
    d_minus = grid.gather(1, index - 1)
    d_center = grid.gather(1, index)
    d_plus = grid.gather(1, index + 1)

    use_right = p_plus >= p_minus
    p_left = torch.where(use_right, p_center, p_minus)
    p_right = torch.where(use_right, p_plus, p_center)
    d_left = torch.where(use_right, d_center, d_minus)
    d_right = torch.where(use_right, d_plus, d_center)

    a_left = torch.sqrt(-2.0 * torch.log(p_left))
    a_right = torch.sqrt(-2.0 * torch.log(p_right))
    mu = d_left + (d_right - d_left) * a_left / (a_left + a_right + 1e-12)

    mu = torch.where(endpoint_low, grid[:, :1], mu)
    mu = torch.where(endpoint_high, grid[:, -1:], mu)
    peak_probability = probabilities.gather(1, raw_index)
    return mu.squeeze(1), peak_probability.squeeze(1)


# =============================================================================
# Train/validation utilities
# =============================================================================

def split_rows(
    rows: Sequence[tuple[str, str]],
    validation_fraction: float,
    seed: int,
    max_train_samples: int | None,
    max_validation_samples: int | None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(rows))
    validation_count = max(1, int(len(rows) * validation_fraction))
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count:]

    train_rows = [rows[int(index)] for index in train_indices]
    validation_rows = [rows[int(index)] for index in validation_indices]
    if max_train_samples is not None:
        train_rows = train_rows[:max_train_samples]
    if max_validation_samples is not None:
        validation_rows = validation_rows[:max_validation_samples]
    if not train_rows or not validation_rows:
        raise ValueError("Both training and validation splits must contain data")
    return train_rows, validation_rows


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def publish_status(
    status_queue: Any,
    status: dict[str, Any],
    terminal: bool = False,
) -> None:
    if terminal:
        status_queue.put(status)
        return
    try:
        status_queue.put_nowait(status)
    except Full:
        try:
            status_queue.get_nowait()
        except Empty:
            pass
        try:
            status_queue.put_nowait(status)
        except Full:
            pass


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    train_loss: float,
    validation_loss: float,
    config: TrainConfig,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "model_type": "depth_probability_field_basis",
        "inference_config": {
            "depth_min_meters": config.depth_min_meters,
            "depth_max_meters": config.depth_max_meters,
            "gaussian_sigma_meters": config.gaussian_sigma_meters,
            "distance_fourier_features": config.distance_fourier_features,
            "model_width": config.model_width,
            "model_depths": config.model_depths,
            "model_basis_rank": config.model_basis_rank,
            "model_decoder_dim": config.model_decoder_dim,
            "model_detail_dim": config.model_detail_dim,
            "model_attention_blocks": config.model_attention_blocks,
            "model_attention_heads": config.model_attention_heads,
            "distance_basis_hidden": config.distance_basis_hidden,
        },
        "config": asdict(config),
    }


def save_checkpoint(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def model_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_model(config: TrainConfig) -> SmallDepthProbabilityModel:
    return SmallDepthProbabilityModel(
        depth_max_meters=config.depth_max_meters,
        distance_fourier_features=config.distance_fourier_features,
        depth_min_meters=config.depth_min_meters,
        width=config.model_width,
        depths=config.model_depths,
        basis_rank=config.model_basis_rank,
        decoder_dim=config.model_decoder_dim,
        detail_dim=config.model_detail_dim,
        n_attention=config.model_attention_blocks,
        attention_heads=config.model_attention_heads,
        basis_hidden=config.distance_basis_hidden,
    )


def train_worker(config: TrainConfig, status_queue: Any, stop_event: Any) -> None:
    try:
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        device = choose_device(config.device)
        use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        archive_root = Path(config.archive_root)
        csv_path = Path(config.csv_path)
        print(f"Reading training pairs from {csv_path}...", flush=True)
        rows = read_csv_rows(csv_path)
        print(f"Loaded {len(rows)} image/depth pairs.", flush=True)
        train_rows, validation_rows = split_rows(
            rows,
            config.validation_fraction,
            config.seed,
            config.max_train_samples,
            config.max_validation_samples,
        )
        print(
            f"Split data: {len(train_rows)} training pairs, "
            f"{len(validation_rows)} validation pairs.",
            flush=True,
        )

        cache_dir = Path(config.cache_dir)
        print(f"Processed samples are cached under {cache_dir}.", flush=True)
        train_dataset = NYUDepthDataset(
            train_rows, archive_root, config.depth_max_meters, cache_dir
        )
        validation_dataset = NYUDepthDataset(
            validation_rows, archive_root, config.depth_max_meters, cache_dir
        )
        warm_dataset_cache(validation_dataset, "validation")

        print("Precomputing deterministic validation queries...", flush=True)
        validation_queries = precompute_validation_queries(
            validation_dataset,
            config.query_distances_per_image,
            config.depth_min_meters,
            config.depth_max_meters,
            config.gaussian_sigma_meters,
            config.seed + 1,
        )

        print("Creating data loaders...", flush=True)
        loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
            collate_fn=pad_variable_batch,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
            collate_fn=pad_variable_batch,
        )

        print(
            "Loading encode-once depth probability field and allocating optimizer...",
            flush=True,
        )
        model = build_model(config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs
        )

        checkpoint_dir = Path(config.checkpoint_dir)
        best_loss = math.inf
        global_step = 0
        total_steps = config.epochs * len(loader)
        parameter_count = model_parameter_count(model)
        print(
            f"Model ready on {device}: {parameter_count:,} parameters; "
            f"{total_steps} optimizer steps planned.",
            flush=True,
        )
        training_started_perf = time.perf_counter()
        training_started_at = datetime.now().astimezone()

        publish_status(
            status_queue,
            {
                "kind": "started",
                "device": str(device),
                "train_samples": len(train_dataset),
                "validation_samples": len(validation_dataset),
                "parameters": parameter_count,
                "total_steps": total_steps,
                "queries_per_image": config.query_distances_per_image,
                "amp": use_amp,
                "started_at": training_started_at.isoformat(timespec="seconds"),
                "checkpoint_dir": str(checkpoint_dir),
            },
        )

        for epoch in range(1, config.epochs + 1):
            if stop_event.is_set():
                break

            print(f"Starting epoch {epoch}/{config.epochs}...", flush=True)
            model.train()
            running_loss = torch.zeros((), device=device)
            train_absolute_error_sum = torch.zeros((), device=device)
            train_prediction_sum = torch.zeros((), device=device)
            train_target_sum = torch.zeros((), device=device)
            train_pixel_count = torch.zeros((), device=device, dtype=torch.long)
            batches_seen = 0
            skipped_train_images = 0

            for batch_index, (images, depths, spatial_valid) in enumerate(loader, start=1):
                if stop_event.is_set():
                    break

                images = images.to(device, non_blocking=True)
                depths = depths.to(device, non_blocking=True)
                spatial_valid = spatial_valid.to(device, non_blocking=True)
                valid_depths = (
                    torch.isfinite(depths)
                    & (depths > 0)
                    & spatial_valid
                    & (depths >= config.depth_min_meters)
                    & (depths <= config.depth_max_meters)
                )

                # Some NYU images contain no valid pixels inside the requested
                # [depth_min_meters, depth_max_meters] interval. They provide no
                # supervision for M(F,d) on that interval, so remove only those
                # samples from the batch instead of crashing or clamping them.
                has_valid_depth = valid_depths.flatten(1).any(dim=1)
                skipped_now = int((~has_valid_depth).sum().item())
                if skipped_now:
                    skipped_train_images += skipped_now
                    images = images[has_valid_depth]
                    depths = depths[has_valid_depth]
                    spatial_valid = spatial_valid[has_valid_depth]
                    valid_depths = valid_depths[has_valid_depth]

                if images.shape[0] == 0:
                    continue

                query_distances = sample_query_distances(
                    depths,
                    valid_depths,
                    config.query_distances_per_image,
                    config.depth_min_meters,
                    config.depth_max_meters,
                    config.gaussian_sigma_meters,
                )
                targets = gaussian_probability_targets(
                    depths,
                    query_distances,
                    config.gaussian_sigma_meters,
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    # IMPORTANT: image is encoded ONCE here. All Q distances are
                    # projected against the same coefficient field in one einsum.
                    logits = model(images, query_distances, logits=True)

                logits_for_loss = logits.float()
                loss = gaussian_probability_loss(
                    logits_for_loss,
                    targets.float(),
                    valid_depths,
                    config.positive_target_weight,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss at epoch {epoch}, batch {batch_index}"
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=GRADIENT_CLIP_NORM,
                    error_if_nonfinite=True,
                )
                optimizer.step()

                (
                    absolute_error_sum,
                    prediction_sum,
                    target_sum,
                    pixel_count,
                ) = probability_metric_sums(
                    logits.detach().float(),
                    targets,
                    valid_depths,
                )
                train_absolute_error_sum += absolute_error_sum
                train_prediction_sum += prediction_sum
                train_target_sum += target_sum
                train_pixel_count += pixel_count
                running_loss += loss.detach()
                batches_seen += 1
                global_step += 1

                if global_step == 1 or global_step % config.status_interval == 0:
                    pixel_count_value = max(int(pixel_count.item()), 1)
                    elapsed_seconds = time.perf_counter() - training_started_perf
                    seconds_per_step = elapsed_seconds / max(global_step, 1)
                    eta_seconds = seconds_per_step * max(total_steps - global_step, 0)
                    estimated_finish = (
                        datetime.now().astimezone() + timedelta(seconds=eta_seconds)
                    )
                    publish_status(
                        status_queue,
                        {
                            "kind": "step",
                            "epoch": epoch,
                            "batch": batch_index,
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "train_loss": float(loss.detach().item()),
                            "probability_mae": float(
                                absolute_error_sum.item() / pixel_count_value
                            ),
                            "prediction_mean": float(
                                prediction_sum.item() / pixel_count_value
                            ),
                            "target_mean": float(
                                target_sum.item() / pixel_count_value
                            ),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "elapsed_seconds": elapsed_seconds,
                            "seconds_per_step": seconds_per_step,
                            "eta_seconds": eta_seconds,
                            "estimated_finish": estimated_finish.isoformat(
                                timespec="seconds"
                            ),
                        },
                    )

            if batches_seen == 0:
                break
            if int(train_pixel_count.item()) == 0:
                raise ValueError("Training contains no valid depth pixels")

            train_loss = float((running_loss / batches_seen).item())
            train_probability_mae = float(
                (train_absolute_error_sum / train_pixel_count).item()
            )
            train_prediction_mean = float(
                (train_prediction_sum / train_pixel_count).item()
            )
            train_target_mean = float((train_target_sum / train_pixel_count).item())

            model.eval()
            validation_total = torch.zeros((), device=device)
            validation_batches = 0
            validation_absolute_error_sum = torch.zeros((), device=device)
            validation_prediction_sum = torch.zeros((), device=device)
            validation_target_sum = torch.zeros((), device=device)
            validation_pixel_count = torch.zeros((), device=device, dtype=torch.long)
            validation_offset = 0
            skipped_validation_images = 0
            latest_inference: dict[str, Any] | None = None

            with torch.no_grad():
                for validation_images, validation_depths, validation_spatial_valid in validation_loader:
                    validation_images = validation_images.to(device, non_blocking=True)
                    validation_depths = validation_depths.to(device, non_blocking=True)
                    validation_spatial_valid = validation_spatial_valid.to(
                        device, non_blocking=True
                    )
                    valid_validation_depths = (
                        torch.isfinite(validation_depths)
                        & (validation_depths > 0)
                        & validation_spatial_valid
                        & (validation_depths >= config.depth_min_meters)
                        & (validation_depths <= config.depth_max_meters)
                    )

                    validation_batch_size = validation_images.shape[0]
                    validation_query_distances = torch.stack(
                        validation_queries[
                            validation_offset : validation_offset + validation_batch_size
                        ]
                    ).to(device, non_blocking=True)
                    validation_offset += validation_batch_size

                    # Keep query indices aligned with the original validation
                    # dataset, then filter the image/depth/query tensors together.
                    has_valid_depth = valid_validation_depths.flatten(1).any(dim=1)
                    skipped_now = int((~has_valid_depth).sum().item())
                    if skipped_now:
                        skipped_validation_images += skipped_now
                        validation_images = validation_images[has_valid_depth]
                        validation_depths = validation_depths[has_valid_depth]
                        validation_spatial_valid = validation_spatial_valid[has_valid_depth]
                        valid_validation_depths = valid_validation_depths[has_valid_depth]
                        validation_query_distances = validation_query_distances[has_valid_depth]

                    if validation_images.shape[0] == 0:
                        continue

                    validation_targets = gaussian_probability_targets(
                        validation_depths,
                        validation_query_distances,
                        config.gaussian_sigma_meters,
                    )
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=use_amp,
                    ):
                        validation_logits = model(
                            validation_images,
                            validation_query_distances,
                            logits=True,
                        )
                    validation_logits = validation_logits.float()
                    validation_loss = gaussian_probability_loss(
                        validation_logits,
                        validation_targets.float(),
                        valid_validation_depths,
                        config.positive_target_weight,
                    )
                    (
                        absolute_error_sum,
                        prediction_sum,
                        target_sum,
                        pixel_count,
                    ) = probability_metric_sums(
                        validation_logits,
                        validation_targets,
                        valid_validation_depths,
                    )
                    validation_absolute_error_sum += absolute_error_sum
                    validation_prediction_sum += prediction_sum
                    validation_target_sum += target_sum
                    validation_pixel_count += pixel_count
                    validation_total += validation_loss.detach()
                    validation_batches += 1

                    if latest_inference is None:
                        preview_distance = torch.full(
                            (1, 1),
                            min(2.0, config.depth_max_meters),
                            dtype=validation_images.dtype,
                            device=device,
                        )
                        with torch.autocast(
                            device_type="cuda",
                            dtype=torch.bfloat16,
                            enabled=use_amp,
                        ):
                            preview_probability = model(
                                validation_images[:1],
                                preview_distance,
                                logits=False,
                            )
                        preview_probability = preview_probability.float()
                        preview_target = gaussian_probability_targets(
                            validation_depths[:1],
                            preview_distance,
                            config.gaussian_sigma_meters,
                        )
                        preview_target = torch.where(
                            valid_validation_depths[:1, None],
                            preview_target,
                            torch.zeros_like(preview_target),
                        )
                        latest_inference = {
                            "prediction": preview_probability[0, 0].cpu().numpy(),
                            "target": preview_target[0, 0].cpu().numpy(),
                            "query_distance": float(preview_distance[0, 0].item()),
                        }

            if validation_batches == 0:
                raise ValueError("Validation contains no batches")
            if int(validation_pixel_count.item()) == 0:
                raise ValueError("Validation contains no valid depth pixels")

            validation_loss = float((validation_total / validation_batches).item())
            validation_probability_mae = float(
                (validation_absolute_error_sum / validation_pixel_count).item()
            )
            validation_prediction_mean = float(
                (validation_prediction_sum / validation_pixel_count).item()
            )
            validation_target_mean = float(
                (validation_target_sum / validation_pixel_count).item()
            )
            scheduler.step()

            payload = checkpoint_payload(
                model,
                optimizer,
                scheduler,
                epoch,
                train_loss,
                validation_loss,
                config,
            )
            save_checkpoint(payload, checkpoint_dir / "model_last.pt")
            is_best = validation_loss < best_loss
            if is_best:
                best_loss = validation_loss
                save_checkpoint(payload, checkpoint_dir / "model_best.pt")

            publish_status(
                status_queue,
                {
                    "kind": "epoch",
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_probability_mae": train_probability_mae,
                    "train_prediction_mean": train_prediction_mean,
                    "train_target_mean": train_target_mean,
                    "validation_loss": validation_loss,
                    "validation_probability_mae": validation_probability_mae,
                    "validation_prediction_mean": validation_prediction_mean,
                    "validation_target_mean": validation_target_mean,
                    "best_validation_loss": best_loss,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "best": is_best,
                    "skipped_train_images": skipped_train_images,
                    "skipped_validation_images": skipped_validation_images,
                    "inference": latest_inference,
                },
            )

        publish_status(
            status_queue,
            {
                "kind": "finished",
                "epochs_completed": epoch if "epoch" in locals() else 0,
                "best_validation_loss": best_loss,
                "checkpoint_dir": str(checkpoint_dir),
                "elapsed_seconds": time.perf_counter() - training_started_perf,
            },
            terminal=True,
        )
    except BaseException as error:
        publish_status(
            status_queue,
            {
                "kind": "error",
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
            terminal=True,
        )
        stop_event.set()


# =============================================================================
# Console monitor
# =============================================================================

def write_inference_preview(inference: dict[str, Any], output_path: Path) -> None:
    prediction = np.asarray(inference["prediction"], dtype=np.float32)
    target = np.asarray(inference["target"], dtype=np.float32)
    error = np.abs(prediction - target)

    def to_image(values: np.ndarray, scale: float) -> np.ndarray:
        values = np.nan_to_num(values, nan=0.0, posinf=scale, neginf=0.0)
        return np.clip(values / max(scale, 1e-6) * 255.0, 0, 255).astype(np.uint8)

    preview = np.concatenate(
        (
            to_image(prediction, 1.0),
            to_image(target, 1.0),
            to_image(error, 1.0),
        ),
        axis=1,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(preview, mode="L").save(output_path)


def format_duration(seconds: float) -> str:
    seconds = max(int(round(seconds)), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def monitor_worker(status_queue: Any, stop_event: Any, checkpoint_dir: str) -> None:
    preview_path = Path(checkpoint_dir) / "latest_inference.png"
    while True:
        try:
            status = status_queue.get(timeout=0.5)
        except Empty:
            if stop_event.is_set():
                return
            continue

        kind = status.get("kind")
        if kind == "started":
            print(
                "Training started: "
                f"device={status['device']}, "
                f"train={status['train_samples']}, "
                f"validation={status['validation_samples']}, "
                f"queries/image={status['queries_per_image']}, "
                f"parameters={status['parameters']:,}, "
                f"bf16_amp={status.get('amp', False)}, "
                f"started={status['started_at']}",
                flush=True,
            )
            print(f"run directory: {status['checkpoint_dir']}", flush=True)
        elif kind == "step":
            now_text = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
            finish_text = datetime.fromisoformat(status["estimated_finish"]).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            print(
                f"[{now_text}] step {status['global_step']}/{status['total_steps']} | "
                f"epoch {status['epoch']} batch {status['batch']} | "
                f"loss={status['train_loss']:.6f} | "
                f"prob_mae={status['probability_mae']:.6f} | "
                f"pred_mean={status['prediction_mean']:.4f} | "
                f"target_mean={status['target_mean']:.4f} | "
                f"lr={status['learning_rate']:.3e} | "
                f"avg={status['seconds_per_step']:.2f}s/step | "
                f"ETA={format_duration(status['eta_seconds'])} "
                f"(~{finish_text})",
                flush=True,
            )
        elif kind == "warning":
            print(
                f"warning: epoch {status['epoch']} batch {status['batch']} | "
                f"{status['message']}",
                flush=True,
            )
        elif kind == "epoch":
            inference = status.get("inference")
            if inference is not None:
                write_inference_preview(inference, preview_path)
                prediction = np.asarray(inference["prediction"])
                target = np.asarray(inference["target"])
                inference_text = (
                    f" | preview(d={inference['query_distance']:.2f}m, "
                    f"pred mean={prediction.mean():.3f}, "
                    f"target mean={target.mean():.3f})"
                )
            else:
                inference_text = ""

            best_marker = " *best*" if status["best"] else ""
            print(
                f"epoch {status['epoch']} complete | "
                f"train_loss={status['train_loss']:.6f} | "
                f"train_prob_mae={status['train_probability_mae']:.6f} | "
                f"train_pred_mean={status['train_prediction_mean']:.4f} | "
                f"train_target_mean={status['train_target_mean']:.4f} | "
                f"val_loss={status['validation_loss']:.6f} | "
                f"val_prob_mae={status['validation_probability_mae']:.6f} | "
                f"val_pred_mean={status['validation_prediction_mean']:.4f} | "
                f"val_target_mean={status['validation_target_mean']:.4f} | "
                f"best_val={status['best_validation_loss']:.6f} | "
                f"skipped(train/val)={status.get('skipped_train_images', 0)}/"
                f"{status.get('skipped_validation_images', 0)}"
                f"{best_marker}{inference_text}",
                flush=True,
            )
            print(f"latest inference: {preview_path}", flush=True)
        elif kind == "finished":
            print(
                "Training finished: "
                f"epochs={status['epochs_completed']}, "
                f"best_val={status['best_validation_loss']:.6f}, "
                f"elapsed={format_duration(status.get('elapsed_seconds', 0.0))}\n"
                f"checkpoints: {status['checkpoint_dir']}",
                flush=True,
            )
            return
        elif kind == "error":
            print(f"Training failed: {status['message']}", file=sys.stderr, flush=True)
            print(status["traceback"], file=sys.stderr, flush=True)
            return


# =============================================================================
# Config / main
# =============================================================================

def make_config() -> TrainConfig:
    if EPOCHS < 1 or BATCH_SIZE < 1 or STATUS_INTERVAL < 1:
        raise ValueError("EPOCHS, BATCH_SIZE, and STATUS_INTERVAL must be positive")
    if not 0.0 < VALIDATION_FRACTION < 1.0:
        raise ValueError("VALIDATION_FRACTION must be between 0 and 1")
    if not 0.0 < DEPTH_MIN_METERS < DEPTH_MAX_METERS:
        raise ValueError("Require 0 < DEPTH_MIN_METERS < DEPTH_MAX_METERS")
    if GAUSSIAN_SIGMA_METERS <= 0:
        raise ValueError("GAUSSIAN_SIGMA_METERS must be positive")
    if DISTANCE_FOURIER_FEATURES < 1 or QUERY_DISTANCES_PER_IMAGE < 1:
        raise ValueError(
            "DISTANCE_FOURIER_FEATURES and QUERY_DISTANCES_PER_IMAGE must be positive"
        )
    if POSITIVE_TARGET_WEIGHT < 0:
        raise ValueError("POSITIVE_TARGET_WEIGHT cannot be negative")
    if MODEL_WIDTH < 1 or MODEL_BASIS_RANK < 1 or MODEL_DECODER_DIM < 1:
        raise ValueError("Model width/rank/decoder dimensions must be positive")

    run_timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    checkpoint_dir = CHECKPOINT_ROOT / run_timestamp

    return TrainConfig(
        archive_root=str(ARCHIVE_ROOT.resolve()),
        csv_path=str(CSV_PATH.resolve()),
        checkpoint_dir=str(checkpoint_dir.resolve()),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        validation_fraction=VALIDATION_FRACTION,
        seed=SEED,
        depth_min_meters=DEPTH_MIN_METERS,
        depth_max_meters=DEPTH_MAX_METERS,
        gaussian_sigma_meters=GAUSSIAN_SIGMA_METERS,
        query_distances_per_image=QUERY_DISTANCES_PER_IMAGE,
        positive_target_weight=POSITIVE_TARGET_WEIGHT,
        status_interval=STATUS_INTERVAL,
        device=DEVICE,
        max_train_samples=MAX_TRAIN_SAMPLES,
        max_validation_samples=MAX_VALIDATION_SAMPLES,
        cache_dir=str(CACHE_DIR.resolve()),
        model_width=MODEL_WIDTH,
        model_depths=MODEL_DEPTHS,
        model_basis_rank=MODEL_BASIS_RANK,
        model_decoder_dim=MODEL_DECODER_DIM,
        model_detail_dim=MODEL_DETAIL_DIM,
        model_attention_blocks=MODEL_ATTENTION_BLOCKS,
        model_attention_heads=MODEL_ATTENTION_HEADS,
        distance_fourier_features=DISTANCE_FOURIER_FEATURES,
        distance_basis_hidden=DISTANCE_BASIS_HIDDEN,
    )


def main() -> int:
    print(f"\n=== TRAIN BUILD: {BUILD_TAG} ===", flush=True)
    print(
        f"model config: width={MODEL_WIDTH}, depths={MODEL_DEPTHS}, "
        f"K={MODEL_BASIS_RANK}, decoder={MODEL_DECODER_DIM}, "
        f"detail={MODEL_DETAIL_DIM}, attention={MODEL_ATTENTION_BLOCKS}",
        flush=True,
    )
    print(
        f"depth query range: {DEPTH_MIN_METERS:.2f}m -> {DEPTH_MAX_METERS:.2f}m | "
        f"sigma={GAUSSIAN_SIGMA_METERS:.2f}m",
        flush=True,
    )
    config = make_config()
    context = mp.get_context("spawn")
    status_queue = context.Queue(maxsize=8)
    stop_event = context.Event()

    monitor = context.Process(
        target=monitor_worker,
        args=(status_queue, stop_event, config.checkpoint_dir),
        name="depth-training-monitor",
    )
    trainer = context.Process(
        target=train_worker,
        args=(config, status_queue, stop_event),
        name="depth-training-worker",
    )

    monitor.start()
    trainer.start()
    interrupted = False
    try:
        while trainer.is_alive():
            trainer.join(timeout=1.0)
    except KeyboardInterrupt:
        interrupted = True
        print("Stopping training after keyboard interrupt...", flush=True)
        stop_event.set()
    finally:
        if trainer.exitcode not in (None, 0):
            stop_event.set()
        trainer.join(timeout=30.0)
        if trainer.is_alive():
            stop_event.set()
            trainer.terminate()
            trainer.join()
        if interrupted:
            monitor.join(timeout=30.0)
        else:
            monitor.join()
        if monitor.is_alive():
            monitor.terminate()
            monitor.join()

    return 0 if trainer.exitcode == 0 else 1


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())