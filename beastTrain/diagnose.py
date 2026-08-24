from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

# Prefer the explicitly named quick-training file if you kept it under that
# filename. If you replaced your normal train.py with it, fall back to train.
try:
    from train_small_eta import SmallDepthProbabilityModel
except ImportError:
    from beastTrain.train import SmallDepthProbabilityModel


ROOT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "test3.jpg"
CHECKPOINT_ROOT = ROOT / "checkpoints_small_sigma01"
OUTPUT_DIR = ROOT / "diagnostics_test3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPS = 1e-6
QUERY_CHUNK = 24

SAMPLE_PIXELS = (
    (0.20, 0.25),
    (0.50, 0.25),
    (0.80, 0.25),
    (0.30, 0.65),
    (0.50, 0.65),
    (0.70, 0.65),
)


def latest_checkpoint(root: Path) -> Path:
    """Prefer the newest timestamped run, with old flat checkpoints as fallback."""
    nested = [p for p in root.glob("*/model_best.pt") if p.is_file()]
    if nested:
        return max(nested, key=lambda p: p.stat().st_mtime)

    flat = root / "model_best.pt"
    if flat.is_file():
        return flat

    last = [p for p in root.glob("*/model_last.pt") if p.is_file()]
    if last:
        print("No model_best.pt yet; using newest model_last.pt instead.")
        return max(last, key=lambda p: p.stat().st_mtime)

    raise FileNotFoundError(
        f"No checkpoint found under {root}. Expected */model_best.pt or model_best.pt."
    )


def load_image(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(f"Test image not found: {path}")
    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def distance_grid(d_min: float, d_max: float, spacing: float, device: str) -> torch.Tensor:
    intervals = max(2, math.ceil((d_max - d_min) / spacing))
    return torch.linspace(d_min, d_max, intervals + 1, device=device)


def load_model():
    checkpoint_path = latest_checkpoint(CHECKPOINT_ROOT)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["inference_config"]

    model = SmallDepthProbabilityModel(
        depth_max_meters=float(config["depth_max_meters"]),
        distance_fourier_features=int(config["distance_fourier_features"]),
        depth_min_meters=float(config.get("depth_min_meters", 0.1)),
        width=int(config["model_width"]),
        depths=tuple(int(x) for x in config["model_depths"]),
        basis_rank=int(config["model_basis_rank"]),
        decoder_dim=int(config["model_decoder_dim"]),
        detail_dim=int(config["model_detail_dim"]),
        n_attention=int(config["model_attention_blocks"]),
        attention_heads=int(config["model_attention_heads"]),
        basis_hidden=int(config["distance_basis_hidden"]),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()

    d_min = float(config.get("depth_min_meters", 0.1))
    d_max = float(config["depth_max_meters"])
    sigma = float(config["gaussian_sigma_meters"])
    distances = distance_grid(d_min, d_max, sigma, DEVICE)

    params = sum(p.numel() for p in model.parameters())
    print(f"checkpoint: {checkpoint_path}")
    print(
        "model: "
        f"{params:,} params | width={config['model_width']} | "
        f"depths={tuple(config['model_depths'])} | K={config['model_basis_rank']} | "
        f"attention={config['model_attention_blocks']}"
    )

    return model, distances, sigma, checkpoint_path


def sweep(model, image: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
    """Encode test3 ONCE, then query the full distance sweep cheaply.

    Returns the old diagnostic layout (D, B, H, W) so the rest of this file
    can keep using its existing fitting/plotting code.
    """
    with torch.inference_mode():
        coefficients = model.encode(image)
        chunks = [
            model.query(coefficients, chunk, logits=False)
            for chunk in distances.split(QUERY_CHUNK)
        ]
        probs = torch.cat(chunks, dim=1)  # (B, D, H, W)
    return probs.permute(1, 0, 2, 3).contiguous()  # (D, B, H, W)


def two_point_fit(probabilities: torch.Tensor, distances: torch.Tensor):
    D = probabilities.shape[0]
    raw_peak = probabilities.argmax(dim=0)
    boundary = (raw_peak == 0) | (raw_peak == D - 1)
    peak = raw_peak.clamp(1, D - 2)
    li, ri = peak - 1, peak + 1

    pl = probabilities.gather(0, li.unsqueeze(0)).squeeze(0)
    pc = probabilities.gather(0, peak.unsqueeze(0)).squeeze(0)
    pr = probabilities.gather(0, ri.unsqueeze(0)).squeeze(0)

    dl = distances[li]
    dc = distances[peak]
    dr = distances[ri]

    use_left = pl >= pr
    d0 = torch.where(use_left, dl, dc)
    d1 = torch.where(use_left, dc, dr)
    p0 = torch.where(use_left, pl, pc).clamp(EPS, 1.0 - EPS)
    p1 = torch.where(use_left, pc, pr).clamp(EPS, 1.0 - EPS)

    a0 = torch.sqrt(-2.0 * torch.log(p0))
    a1 = torch.sqrt(-2.0 * torch.log(p1))
    denom = (a0 + a1).clamp_min(EPS)

    mu = d0 + (d1 - d0) * a0 / denom
    sigma = (d1 - d0) / denom

    # If the actual maximum is at an endpoint, interpolation has no sample on
    # the other side. Keep the endpoint instead of inventing an interior peak.
    endpoint_mu = distances[raw_peak]
    mu = torch.where(boundary, endpoint_mu, mu)
    sigma = torch.where(boundary, torch.full_like(sigma, float("nan")), sigma)
    return mu, sigma


def three_point_fit(probabilities: torch.Tensor, distances: torch.Tensor):
    D = probabilities.shape[0]
    raw_peak = probabilities.argmax(dim=0)
    boundary = (raw_peak == 0) | (raw_peak == D - 1)
    peak = raw_peak.clamp(1, D - 2)
    li, ri = peak - 1, peak + 1

    pl = probabilities.gather(0, li.unsqueeze(0)).squeeze(0).clamp(EPS, 1.0 - EPS)
    pc = probabilities.gather(0, peak.unsqueeze(0)).squeeze(0).clamp(EPS, 1.0 - EPS)
    pr = probabilities.gather(0, ri.unsqueeze(0)).squeeze(0).clamp(EPS, 1.0 - EPS)

    dc = distances[peak]
    step = float((distances[1] - distances[0]).item())

    yl, yc, yr = torch.log(pl), torch.log(pc), torch.log(pr)
    curvature = yl - 2.0 * yc + yr
    valid = (curvature < -EPS) & ~boundary

    offset = torch.zeros_like(curvature)
    offset[valid] = 0.5 * (yl[valid] - yr[valid]) / curvature[valid]
    offset = offset.clamp(-1.0, 1.0)

    mu = dc + offset * step
    mu = torch.where(boundary, distances[raw_peak], mu)

    sigma = torch.full_like(mu, float("nan"))
    sigma[valid] = step / torch.sqrt(-curvature[valid])

    log_amplitude = yc.clone()
    log_amplitude[valid] = yc[valid] + 0.5 * ((mu[valid] - dc[valid]) / sigma[valid]) ** 2
    amplitude = torch.exp(log_amplitude).clamp(0.0, 1.0)
    return mu, sigma, amplitude, valid


def fit_one_two_point(distances: np.ndarray, probs: np.ndarray):
    peak = int(np.argmax(probs))
    if peak == 0 or peak == len(distances) - 1:
        return float(distances[peak]), float("nan")

    pl, pc, pr = probs[peak - 1], probs[peak], probs[peak + 1]
    dl, dc, dr = distances[peak - 1], distances[peak], distances[peak + 1]

    if pl >= pr:
        d0, p0, d1, p1 = dl, pl, dc, pc
    else:
        d0, p0, d1, p1 = dc, pc, dr, pr

    p0 = min(1.0 - EPS, max(EPS, float(p0)))
    p1 = min(1.0 - EPS, max(EPS, float(p1)))
    a0, a1 = math.sqrt(-2.0 * math.log(p0)), math.sqrt(-2.0 * math.log(p1))
    denom = max(a0 + a1, EPS)
    return d0 + (d1 - d0) * a0 / denom, (d1 - d0) / denom


def fit_one_three_point(distances: np.ndarray, probs: np.ndarray):
    peak = int(np.argmax(probs))
    if peak == 0 or peak == len(distances) - 1:
        return float(distances[peak]), float("nan"), float(probs[peak])

    dl, dc, dr = distances[peak - 1:peak + 2]
    pl, pc, pr = np.clip(probs[peak - 1:peak + 2], EPS, 1.0 - EPS)
    a, b, c = np.polyfit(
        np.array([dl, dc, dr], dtype=np.float64),
        np.log(np.array([pl, pc, pr], dtype=np.float64)),
        2,
    )

    if a >= 0:
        return float(dc), float("nan"), float(pc)

    mu = -b / (2.0 * a)
    sigma = math.sqrt(-1.0 / (2.0 * a))
    amplitude = math.exp(a * mu * mu + b * mu + c)
    return float(mu), float(sigma), float(np.clip(amplitude, 0.0, 1.0))


def save_depth(depth: torch.Tensor, path: Path, depth_min: float, depth_max: float):
    x = depth.detach().cpu().numpy()
    x = np.clip(x, depth_min, depth_max)
    x = (x - depth_min) / max(depth_max - depth_min, 1e-6)
    Image.fromarray((x * 255.0).astype(np.uint8), mode="L").save(path)


def save_inverse_depth(depth: torch.Tensor, path: Path, depth_min: float, depth_max: float):
    x = np.clip(depth.detach().cpu().numpy(), depth_min, depth_max)
    inv = 1.0 / x
    lo, hi = np.percentile(inv, (2.0, 98.0))
    image = np.clip((inv - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    Image.fromarray((image * 255.0).astype(np.uint8), mode="L").save(path)


def save_difference(a: torch.Tensor, b: torch.Tensor, path: Path):
    diff = torch.abs(a - b).detach().cpu().numpy()
    scale = max(float(np.percentile(diff, 99)), 1e-6)
    image = np.clip(diff / scale, 0.0, 1.0)
    Image.fromarray((image * 255.0).astype(np.uint8), mode="L").save(path)


def save_sample_locations(image: torch.Tensor, path: Path):
    arr = (image[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    h, w = arr.shape[:2]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(arr)
    for i, (xf, yf) in enumerate(SAMPLE_PIXELS, start=1):
        x, y = int(xf * (w - 1)), int(yf * (h - 1))
        ax.scatter(x, y, s=60)
        ax.text(x + 8, y - 8, str(i), fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_curves(probabilities: torch.Tensor, distances: torch.Tensor, path: Path):
    probs = probabilities[:, 0].detach().cpu().numpy()
    d = distances.detach().cpu().numpy()
    h, w = probs.shape[1:]

    fig, ax = plt.subplots(figsize=(14, 8))
    for i, (xf, yf) in enumerate(SAMPLE_PIXELS, start=1):
        x, y = int(xf * (w - 1)), int(yf * (h - 1))
        p = probs[:, y, x]

        line, = ax.plot(d, p, marker="o", markersize=3, linewidth=1.2, label=f"P{i} samples")
        mu2, sigma2 = fit_one_two_point(d, p)
        mu3, sigma3, amp3 = fit_one_three_point(d, p)
        dense = np.linspace(d[0], d[-1], 1000)

        if np.isfinite(sigma2) and sigma2 > 0:
            fit2 = np.exp(-((dense - mu2) ** 2) / (2.0 * sigma2 * sigma2))
            ax.plot(dense, fit2, "--", color=line.get_color(), alpha=0.5)

        if np.isfinite(sigma3) and sigma3 > 0:
            fit3 = amp3 * np.exp(-((dense - mu3) ** 2) / (2.0 * sigma3 * sigma3))
            ax.plot(dense, fit3, ":", color=line.get_color(), linewidth=2)

        print(
            f"P{i} ({x},{y}) | peak={d[np.argmax(p)]:.3f}m p={p.max():.3f} | "
            f"2pt mu={mu2:.3f} sigma={sigma2:.3f} | "
            f"3pt mu={mu3:.3f} sigma={sigma3:.3f} A={amp3:.3f}"
        )

    ax.set_xlabel("Distance d (m)")
    ax.set_ylabel("Probability")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("test3.jpg probability curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, distances, target_sigma, checkpoint_path = load_model()
    image = load_image(IMAGE_PATH).to(DEVICE)
    print(f"image: {IMAGE_PATH} | shape={tuple(image.shape)} | device={DEVICE}")
    print(f"queries: {len(distances)} from {distances[0].item():.2f}m to {distances[-1].item():.2f}m")
    print("encoding test3 once and sweeping distances...")

    probabilities = sweep(model, image, distances)

    depth2, sigma2 = two_point_fit(probabilities, distances)
    depth3, sigma3, amplitude3, valid3 = three_point_fit(probabilities, distances)

    depth2, depth3 = depth2[0], depth3[0]
    sigma2, sigma3 = sigma2[0], sigma3[0]
    amplitude3, valid3 = amplitude3[0], valid3[0]

    depth_min, depth_max = float(distances[0].item()), float(distances[-1].item())
    diff = torch.abs(depth2 - depth3)
    peak = probabilities.argmax(dim=0)[0]
    boundary = (peak == 0) | (peak == probabilities.shape[0] - 1)

    save_depth(depth2, OUTPUT_DIR / "depth_2point.png", depth_min, depth_max)
    save_depth(depth3, OUTPUT_DIR / "depth_3point.png", depth_min, depth_max)
    save_inverse_depth(depth2, OUTPUT_DIR / "depth_2point_inverse.png", depth_min, depth_max)
    save_inverse_depth(depth3, OUTPUT_DIR / "depth_3point_inverse.png", depth_min, depth_max)
    save_difference(depth2, depth3, OUTPUT_DIR / "fit_disagreement.png")
    save_sample_locations(image.cpu(), OUTPUT_DIR / "sample_pixels.png")
    save_curves(probabilities, distances, OUTPUT_DIR / "probability_curves.png")

    valid_sigma = sigma3[valid3 & torch.isfinite(sigma3)]
    valid_amp = amplitude3[valid3]

    print()
    print(f"checkpoint used: {checkpoint_path}")
    print(f"query spacing: {float((distances[1] - distances[0]).item()):.3f} m")
    print(f"training sigma: {target_sigma:.3f} m")
    print(f"2pt vs 3pt MAE: {diff.mean().item():.4f} m")
    print(f"2pt vs 3pt max: {diff.max().item():.4f} m")
    print(f"difference > 0.10m: {(diff > 0.10).float().mean().item():.2%}")
    print(f"difference > 0.25m: {(diff > 0.25).float().mean().item():.2%}")
    print(f"difference > 0.50m: {(diff > 0.50).float().mean().item():.2%}")
    print(f"invalid 3pt curvature: {(~valid3).float().mean().item():.2%}")
    print(f"peak at search boundary: {boundary.float().mean().item():.2%}")
    if valid_amp.numel():
        print(f"mean 3pt amplitude: {valid_amp.mean().item():.4f}")
    if valid_sigma.numel():
        print(f"mean 3pt sigma: {valid_sigma.mean().item():.4f} m")
        print(f"median 3pt sigma: {valid_sigma.median().item():.4f} m")

    print(f"saved diagnostics to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()