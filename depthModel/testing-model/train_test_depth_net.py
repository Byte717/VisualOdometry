"""
train_test_depth_net.py
========================

Objective effectiveness test for TwoFrameDepthNet (depth_net.py).

WHAT THIS TESTS AND WHY:
The architecture's central claim (Stage 3 of the spec) is that it can invert
motion parallax: nearby things shift more between frame_i and frame_j than
far things, and the network should learn to read that shift back out as
depth. We can test exactly this claim, in isolation, with synthetic data
where we control the ground truth exactly:

  1. Generate a random textured scene with a known, exact depth map D(x, y).
  2. Warp it by a known camera translation, where the per-pixel pixel-shift
     is physically derived from D(x, y) (shift = K / depth -- real inverse
     motion-parallax law). This gives us (frame_i, frame_j, D_ground_truth)
     triples for free, with no need for real sensors, calibration, or a
     downloaded dataset.
  3. Train the network to predict D from (frame_i, frame_j) only.
  4. Evaluate with the standard monocular-depth metrics (AbsRel, RMSE, delta1)
     used in the depth-estimation literature, on a held-out synthetic set.

WHAT THIS DOES **NOT** TEST (explicitly out of scope, stated for honesty):
  - Real camera sensor noise, motion blur, rolling shutter, non-Lambertian
    surfaces (reflections/specular highlights), dynamic objects.
  - Real-world scale ambiguity (here we KNOW the camera baseline/K constant
    used to build the training data, which is why the network can learn a
    metric scale at all -- see the earlier discussion of scale ambiguity in
    monocular-only inference).
  - Wall-clock speed on real deployment hardware (embedded GPU/NPU). We
    report CPU latency here only as a rough proxy, clearly labeled as such.
  - End-to-end pose (x, y, z, roll, pitch, yaw) accuracy -- this pipeline
    only outputs depth, not pose (as established earlier).

This script is therefore a necessary-but-not-sufficient test: if the model
fails here, it cannot possibly work in the real world. If it succeeds here,
that's evidence the architecture is *capable* of learning the intended
geometric mapping -- real-world validation would still be required.
"""

import time
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from depth_net import TwoFrameDepthNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------
def random_texture(batch_size, H, W, device):
    """Generate a batch of richly-textured RGB images. Correlation-based
    matching (Stage 2) has zero signal on flat/untextured regions, so the
    synthetic scene needs texture everywhere, same as it would in the real
    world (this is also why real cost-volume methods struggle on blank walls)."""
    low_res = torch.rand(batch_size, 3, H // 8, W // 8, device=device)
    smooth = F.interpolate(low_res, size=(H, W), mode="bicubic", align_corners=False)
    speckle = torch.rand(batch_size, 3, H, W, device=device)
    tex = 0.6 * smooth + 0.4 * speckle
    tex = (tex - tex.amin(dim=(1, 2, 3), keepdim=True)) / (
        tex.amax(dim=(1, 2, 3), keepdim=True) - tex.amin(dim=(1, 2, 3), keepdim=True) + 1e-6
    )
    return tex  # (B, 3, H, W), values in [0, 1]


def random_depth_map(batch_size, H, W, device, bg_range=(8.0, 20.0), fg_range=(1.0, 6.0)):
    """Smooth background depth field + a handful of hard-edged near-field
    'objects', so the test scene has both smooth gradients and sharp depth
    discontinuities (the case that stresses the expected-value depth head)."""
    depths = torch.zeros(batch_size, 1, H, W, device=device)
    yy, xx = torch.meshgrid(
        torch.linspace(0, 1, H, device=device),
        torch.linspace(0, 1, W, device=device),
        indexing="ij",
    )
    for b in range(batch_size):
        low_res = torch.rand(1, 1, 6, 6, device=device)
        bg = F.interpolate(low_res, size=(H, W), mode="bicubic", align_corners=False)[0, 0]
        bg = bg_range[0] + (bg - bg.min()) / (bg.max() - bg.min() + 1e-6) * (bg_range[1] - bg_range[0])

        d = bg.clone()
        n_objects = torch.randint(1, 4, (1,)).item()
        for _ in range(n_objects):
            cx, cy = torch.rand(2).tolist()
            radius = 0.08 + 0.15 * torch.rand(1).item()
            obj_depth = fg_range[0] + torch.rand(1).item() * (fg_range[1] - fg_range[0])
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < radius ** 2
            d[mask] = obj_depth
        depths[b, 0] = d
    return depths  # (B, 1, H, W)


def warp_by_depth(texture, depth, K):
    """Backward-warp `texture` to synthesize frame_j from frame_i, using the
    inverse motion-parallax law shift(x, y) = K / depth(x, y) pixels of
    purely horizontal translation. This is a simplified (translation-only,
    no rotation) stand-in for real camera motion parallax."""
    B, C, H, W = texture.shape
    shift_px = K / depth  # (B, 1, H, W), larger shift <=> closer object

    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=texture.device),
        torch.linspace(-1, 1, W, device=texture.device),
        indexing="ij",
    )
    xx = xx.unsqueeze(0).expand(B, -1, -1)
    yy = yy.unsqueeze(0).expand(B, -1, -1)

    shift_norm = 2.0 * shift_px[:, 0] / (W - 1)
    grid_x = xx - shift_norm
    grid_y = yy
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, H, W, 2)

    warped = F.grid_sample(texture, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return warped


def generate_batch(batch_size, H, W, device, K=4.0, min_depth=1.0, max_depth=20.0):
    texture = random_texture(batch_size, H, W, device)
    depth_gt = random_depth_map(batch_size, H, W, device, bg_range=(8.0, max_depth), fg_range=(min_depth, 6.0))
    frame_i = texture
    frame_j = warp_by_depth(texture, depth_gt, K)
    return frame_i, frame_j, depth_gt


# ---------------------------------------------------------------------------
# Metrics (standard monocular depth-estimation metrics)
# ---------------------------------------------------------------------------
def depth_metrics(pred, gt):
    pred = pred.clamp(min=1e-3)
    gt = gt.clamp(min=1e-3)
    abs_rel = (torch.abs(pred - gt) / gt).mean().item()
    rmse = torch.sqrt(((pred - gt) ** 2).mean()).item()
    ratio = torch.maximum(pred / gt, gt / pred)
    delta1 = (ratio < 1.25).float().mean().item()
    return {"AbsRel": abs_rel, "RMSE": rmse, "delta1": delta1}


def quantize_to_bins(depth, bin_centers):
    """Nearest-center bin assignment, used as the cross-entropy target."""
    # depth: (B, 1, H, W), bin_centers: (N,)
    B, _, H, W = depth.shape
    d = depth.view(B, 1, H, W)
    centers = bin_centers.view(1, -1, 1, 1)
    dist = torch.abs(d - centers)  # (B, N, H, W)
    idx = torch.argmin(dist, dim=1)  # (B, H, W)
    return idx


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train():
    # NOTE: sized for a 1-core CPU sandbox (no GPU available in this
    # environment). On a GPU, or even a multi-core CPU, resolution, channel
    # widths, epochs, and batch size should all be scaled up substantially --
    # this config is deliberately the smallest one that still cleanly shows
    # a learning curve, not a claim about the architecture's real capacity.
    H, W = 64, 64
    K = 4.0
    MIN_DEPTH, MAX_DEPTH = 1.0, 20.0
    BATCH_SIZE = 6
    EPOCHS = 50
    STEPS_PER_EPOCH = 8
    LR = 1e-3

    model = TwoFrameDepthNet(
        feat_channels=16,
        max_disp=4,
        num_bins=24,
        min_depth=MIN_DEPTH,
        max_depth=MAX_DEPTH,
        bin_spacing="log",
        use_f2_in_decoder=True,
        decoder_base_ch=16,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    print(f"Device: {DEVICE}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    ce_loss_fn = nn.CrossEntropyLoss()

    # Fixed held-out validation batch (generated once, reused every epoch,
    # so metric improvement over epochs is a genuine learning curve and not
    # noise from re-randomizing the eval set every time).
    val_i, val_j, val_gt = generate_batch(12, H, W, DEVICE, K=K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH)

    train_losses = []
    val_absrel_hist = []
    val_rmse_hist = []
    val_delta1_hist = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for _ in range(STEPS_PER_EPOCH):
            fi, fj, gt = generate_batch(BATCH_SIZE, H, W, DEVICE, K=K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH)
            out = model(fi, fj)

            bin_idx = quantize_to_bins(gt, model.depth_head.bin_centers)
            ce = ce_loss_fn(out["logits"], bin_idx)
            l1 = F.l1_loss(out["depth"], gt)
            loss = ce + 0.1 * l1

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= STEPS_PER_EPOCH
        train_losses.append(epoch_loss)

        model.eval()
        with torch.no_grad():
            val_out = model(val_i, val_j)
            m = depth_metrics(val_out["depth"], val_gt)
        val_absrel_hist.append(m["AbsRel"])
        val_rmse_hist.append(m["RMSE"])
        val_delta1_hist.append(m["delta1"])

        if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
            print(
                f"Epoch {epoch:3d}/{EPOCHS} | train_loss={epoch_loss:.4f} | "
                f"val AbsRel={m['AbsRel']:.4f} RMSE={m['RMSE']:.4f} delta1={m['delta1']:.4f}"
            )

    # -----------------------------------------------------------------
    # Final held-out evaluation on a FRESH synthetic test set (never seen
    # during training or used for the running validation curve above).
    # -----------------------------------------------------------------
    model.eval()
    test_i, test_j, test_gt = generate_batch(32, H, W, DEVICE, K=K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH)
    with torch.no_grad():
        test_out = model(test_i, test_j)
    test_metrics = depth_metrics(test_out["depth"], test_gt)
    print("\n=== Final held-out test metrics (32 fresh synthetic scenes) ===")
    for k, v in test_metrics.items():
        print(f"  {k:8s}: {v:.4f}")

    # Break down accuracy by depth range: near objects (shift near the edge
    # of the 4px correlation search window) vs far background (shift << 1px).
    # This directly tests the range-vs-precision tradeoff flagged in the
    # architecture review.
    with torch.no_grad():
        near_mask = test_gt < 6.0
        far_mask = test_gt >= 6.0
        near_metrics = depth_metrics(test_out["depth"][near_mask], test_gt[near_mask])
        far_metrics = depth_metrics(test_out["depth"][far_mask], test_gt[far_mask])
    print("\n--- Breakdown by depth range ---")
    print(f"  Near objects (<6m):  AbsRel={near_metrics['AbsRel']:.4f}  delta1={near_metrics['delta1']:.4f}")
    print(f"  Far background (>=6m): AbsRel={far_metrics['AbsRel']:.4f}  delta1={far_metrics['delta1']:.4f}")

    # -----------------------------------------------------------------
    # Inference latency benchmark
    # -----------------------------------------------------------------
    model.eval()
    bench_i, bench_j, _ = generate_batch(1, 128, 128, DEVICE, K=K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH)
    with torch.no_grad():
        for _ in range(3):  # warmup
            model(bench_i, bench_j)
        n_runs = 15
        t0 = time.time()
        for _ in range(n_runs):
            model(bench_i, bench_j)
        t1 = time.time()
    latency_ms = (t1 - t0) / n_runs * 1000
    print(f"\n=== Inference latency ({DEVICE}, 128x128, batch=1) ===")
    print(f"  {latency_ms:.1f} ms/pair  (~{1000/latency_ms:.1f} FPS)")
    print("  NOTE: this is a CPU benchmark in a sandboxed environment; it is a")
    print("  rough architectural proxy only, NOT a substitute for profiling on")
    print("  target deployment hardware (embedded GPU/NPU).")

    # -----------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(train_losses)
    axes[0].set_title("Training loss (CE + 0.1*L1)")
    axes[0].set_xlabel("epoch")
    axes[0].grid(alpha=0.3)

    axes[1].plot(val_absrel_hist, label="AbsRel")
    axes[1].plot(val_delta1_hist, label="delta1 (accuracy)")
    axes[1].set_title("Held-out validation metrics")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(val_rmse_hist, color="tab:red")
    axes[2].set_title("Validation RMSE (meters)")
    axes[2].set_xlabel("epoch")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=130)
    print("\nSaved training_curves.png")

    # Qualitative comparison: frame_i, ground truth depth, predicted depth, error map
    n_show = 4
    fig, axes = plt.subplots(n_show, 4, figsize=(14, 3.2 * n_show))
    for row in range(n_show):
        img = test_i[row].permute(1, 2, 0).cpu().numpy()
        gt_d = test_gt[row, 0].cpu().numpy()
        pred_d = test_out["depth"][row, 0].cpu().numpy()
        err = abs(gt_d - pred_d)

        axes[row, 0].imshow(img)
        axes[row, 0].set_title("frame_i (input)")
        im1 = axes[row, 1].imshow(gt_d, cmap="viridis", vmin=MIN_DEPTH, vmax=MAX_DEPTH)
        axes[row, 1].set_title("ground truth depth")
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046)
        im2 = axes[row, 2].imshow(pred_d, cmap="viridis", vmin=MIN_DEPTH, vmax=MAX_DEPTH)
        axes[row, 2].set_title("predicted depth")
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046)
        im3 = axes[row, 3].imshow(err, cmap="hot", vmin=0, vmax=5)
        axes[row, 3].set_title("|error| (m)")
        plt.colorbar(im3, ax=axes[row, 3], fraction=0.046)
        for ax in axes[row]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig("qualitative_results.png", dpi=130)
    print("Saved qualitative_results.png")

    return {
        "test_metrics": test_metrics,
        "near_metrics": near_metrics,
        "far_metrics": far_metrics,
        "latency_ms": latency_ms,
        "n_params": n_params,
    }


if __name__ == "__main__":
    results = train()
    print("\n=== SUMMARY ===")
    print(results)
