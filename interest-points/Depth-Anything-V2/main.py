"""
Depth Anything V2 webcam demo + stable, well-spread interest points.

Interest-point pipeline (per frame):

    1. Score map   : structure tensor -> minimum eigenvalue (your original algorithm).
    2. Track       : pyramidal Lucas-Kanade on the existing points, with a
                     forward-backward check to reject bad tracks.
    3. Cull        : drop lost / out-of-frame / no-longer-corner-like points
                     (hysteresis: keep threshold < admit threshold).
    4. Smooth      : One Euro filter on the displayed positions.
    5. Refill      : ONLY if we are below N points, detect new candidates in
                     free space and pick them with ANMS (spatial spread).

Keys:  q = quit   m = toggle STABLE / LEGACY (your old top-N per frame)   r = reset points
"""
import time
from dataclasses import dataclass

import cv2
import numpy as np


# =============================================================================
# Legacy detector (unchanged from your original) -- kept for A/B comparison
# =============================================================================
def get_camera_interest_points(image, max_points=50):
    """
    Computes spatial interest points directly from the camera frame's structure tensor.
    """
    # Step 1: Consider image intensity as mu (mean)
    mu = image.astype(np.float32)

    # Step 2: Find mu_x and mu_y using Sobel derivatives
    mu_x = cv2.Sobel(mu, cv2.CV_32F, 1, 0, ksize=3)
    mu_y = cv2.Sobel(mu, cv2.CV_32F, 0, 1, ksize=3)

    # Step 3: Find J_weighted (with rho^2 = 1, so no variance weighting)
    Ixx = mu_x * mu_x
    Iyy = mu_y * mu_y
    Ixy = mu_x * mu_y

    # Aggregate the tensor components over a local neighborhood (e.g., 5x5 window)
    window_size = 5
    J_xx = cv2.GaussianBlur(Ixx, (window_size, window_size), 0)
    J_yy = cv2.GaussianBlur(Iyy, (window_size, window_size), 0)
    J_xy = cv2.GaussianBlur(Ixy, (window_size, window_size), 0)

    # Step 4: Find eigenvalues of the 2x2 matrix J for every pixel
    trace = J_xx + J_yy
    det = (J_xx * J_yy) - (J_xy * J_xy)

    discriminant = np.sqrt(np.maximum(trace**2 - 4 * det, 0))
    eigenvalues_min = (trace - discriminant) / 2.0

    # Step 5: Rank points based on importance
    local_max = cv2.dilate(eigenvalues_min, np.ones((7, 7)))
    is_local_max = (eigenvalues_min == local_max) & (eigenvalues_min > 0.05 * eigenvalues_min.max())

    y_coords, x_coords = np.where(is_local_max)
    scores = eigenvalues_min[y_coords, x_coords]
    sorted_indices = np.argsort(scores)[::-1][:max_points]

    top_x = x_coords[sorted_indices]
    top_y = y_coords[sorted_indices]

    return np.column_stack((top_x, top_y))


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class TrackerConfig:
    # --- how many points, and how far apart -----------------------------------
    n_points: int = 35          # target number of live points
    min_dist: int = 24          # hard minimum spacing (px) when admitting new points
    merge_dist: float = 12.0    # two live tracks closer than this -> drop the younger

    # --- candidate pool (guarantees every part of the frame gets considered) ---
    grid_cols: int = 8
    grid_rows: int = 6
    pool_per_cell: int = 6      # best free-space local maxima kept per grid cell
    nms_window: int = 7         # local-maximum window (same as your 7x7 dilate)
    border: int = 12            # don't admit points closer than this to the image edge

    # --- thresholds: ABSOLUTE on purpose ---------------------------------------
    # Units are (gray-levels / pixel)^2. Calibrated on synthetic data:
    #   sensor noise sigma=3  -> false corners peak around 6  (sigma=5 -> ~14)
    #   a real corner w/ 20 gray levels of contrast -> about 32
    # A point is only *admitted* above admit_thresh but *kept* down to keep_thresh
    # (hysteresis). Raise both if flat walls sprout points (noisy/dim webcam);
    # lower them if low-contrast scenes get too few points.
    admit_thresh: float = 20.0
    keep_thresh: float = 6.0

    # --- Lucas-Kanade tracking ---------------------------------------------------
    lk_win: tuple = (21, 21)
    lk_levels: int = 3
    lk_criteria: tuple = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    fb_thresh: float = 1.0      # forward-backward error (px) above which a track is rejected
    edge_margin: int = 4        # drop tracks this close to the frame edge

    # --- ANMS ------------------------------------------------------------------------
    c_robust: float = 0.9       # j suppresses i only if score_j * c_robust > score_i

    # --- One Euro filter (positions in px, time in s) --------------------------------
    oe_min_cutoff: float = 0.8  # Hz. LOWER = steadier when still
    oe_beta: float = 0.2        # HIGHER = less lag when moving fast. (0.03 lagged ~2.5px at
                                # 90 px/s of camera motion; 0.2 gives ~0.7px, same stillness)
    oe_d_cutoff: float = 1.0    # Hz. smoothing of the velocity estimate

    # --- churn control ------------------------------------------------------------------
    cooldown_frames: int = 20   # don't re-admit a point where one just died


# =============================================================================
# Building blocks
# =============================================================================
def min_eigenvalue_map(gray):
    """
    Minimum eigenvalue of the structure tensor J at every pixel (Shi-Tomasi metric).

    Same steps as your original, with two changes:
      * Sobel is scaled by 1/8 so gradients are in gray-levels/pixel. That makes
        the score independent of Sobel's gain, so we can use absolute thresholds.
      * Eigenvalue uses the algebraically equal but better-conditioned form
        sqrt((Jxx-Jyy)^2 + 4 Jxy^2)  ( == sqrt(trace^2 - 4 det) ).
    """
    mu = gray.astype(np.float32)
    mu_x = cv2.Sobel(mu, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    mu_y = cv2.Sobel(mu, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)

    J_xx = cv2.GaussianBlur(mu_x * mu_x, (5, 5), 0)
    J_yy = cv2.GaussianBlur(mu_y * mu_y, (5, 5), 0)
    J_xy = cv2.GaussianBlur(mu_x * mu_y, (5, 5), 0)

    trace = J_xx + J_yy
    disc = np.sqrt((J_xx - J_yy) ** 2 + 4.0 * J_xy ** 2)
    return (trace - disc) / 2.0


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def one_euro_step(x, x_hat_prev, dx_hat_prev, dt, min_cutoff, beta, d_cutoff):
    """
    Vectorised One Euro filter step for N 2-D points (arrays of shape (N, 2)).

    Slow motion  -> low cutoff -> heavy smoothing (points sit still).
    Fast motion  -> cutoff rises with speed -> little lag.
    Speed is the vector norm, so smoothing is isotropic (no x/y asymmetry).
    """
    dx = (x - x_hat_prev) / dt
    a_d = _alpha(d_cutoff, dt)
    dx_hat = a_d * dx + (1.0 - a_d) * dx_hat_prev

    speed = np.linalg.norm(dx_hat, axis=1, keepdims=True)
    cutoff = min_cutoff + beta * speed
    a = _alpha(cutoff, dt)
    x_hat = a * x + (1.0 - a) * x_hat_prev
    return x_hat.astype(np.float32), dx_hat.astype(np.float32)


def build_candidate_pool(score, local_max, admit_thresh, exclude_mask, cfg):
    """
    Local maxima above the admit threshold, in free space only, bucketed per grid
    cell so that a single high-contrast object cannot fill the whole pool.
    Returns (xy (M,2) int, scores (M,)).
    """
    h, w = score.shape
    is_max = (score == local_max) & (score >= admit_thresh) & (exclude_mask == 0)
    b = cfg.border
    is_max[:b, :] = False
    is_max[-b:, :] = False
    is_max[:, :b] = False
    is_max[:, -b:] = False

    ys, xs = np.nonzero(is_max)
    if len(xs) == 0:
        return np.empty((0, 2), np.int32), np.empty(0, np.float32)
    sc = score[ys, xs]

    cx = np.minimum((xs * cfg.grid_cols) // w, cfg.grid_cols - 1)
    cy = np.minimum((ys * cfg.grid_rows) // h, cfg.grid_rows - 1)
    cell = cy * cfg.grid_cols + cx

    # sort by (cell, descending score), then keep the first pool_per_cell of each cell
    order = np.lexsort((-sc, cell))
    cell_sorted = cell[order]
    first = np.r_[0, np.flatnonzero(np.diff(cell_sorted)) + 1]
    counts = np.diff(np.r_[first, len(order)])
    rank = np.arange(len(order)) - np.repeat(first, counts)
    keep = order[rank < cfg.pool_per_cell]

    return np.column_stack((xs[keep], ys[keep])).astype(np.int32), sc[keep].astype(np.float32)


def anms_select(cand_xy, cand_score, n_select, existing_xy, min_dist, c_robust, diag):
    """
    Adaptive Non-Maximal Suppression (Brown, Szeliski, Winder).

    Each candidate gets a suppression radius: the distance to the nearest point
    that is significantly stronger. Live tracks count as infinitely strong, so a
    candidate near an existing track gets a small radius and loses to candidates
    in under-covered regions. We take the largest radii first, with a greedy
    hard minimum-spacing check (ANMS alone lets near-equal-score neighbours through).
    Returns indices into cand_xy.
    """
    n = len(cand_xy)
    if n == 0 or n_select <= 0:
        return np.empty(0, np.int64)

    xy = cand_xy.astype(np.float32)
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    stronger = (cand_score[None, :] * c_robust) > cand_score[:, None]   # [i, j]: j beats i
    r2 = np.where(stronger, d2, np.inf).min(axis=1)

    if len(existing_xy):
        ex = np.asarray(existing_xy, np.float32)
        d2e = ((xy[:, None, :] - ex[None, :, :]) ** 2).sum(-1).min(axis=1)
        r2 = np.minimum(r2, d2e)

    r2[np.isinf(r2)] = float(diag) ** 2      # strongest point, nothing else on screen

    accepted = []
    accepted_xy = []
    for i in np.argsort(-r2):
        if r2[i] < float(min_dist) ** 2:
            break                             # sorted: everything after is even tighter
        if accepted_xy:
            dmin2 = ((np.asarray(accepted_xy) - xy[i]) ** 2).sum(1).min()
            if dmin2 < float(min_dist) ** 2:
                continue
        accepted.append(int(i))
        accepted_xy.append(xy[i])
        if len(accepted) == n_select:
            break
    return np.asarray(accepted, np.int64)


# =============================================================================
# The tracker
# =============================================================================
class StableInterestPoints:
    """
    Persistent interest points: tracked, hysteresis-culled, filtered, and refilled
    only where the scene is under-covered.

    update() returns (positions, ages, ids):
        positions : (N, 2) float32 One-Euro-smoothed positions (use these for display)
        ages      : (N,) frames since each point was born
        ids       : (N,) permanent identity of each point
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or TrackerConfig()
        self._nms_kernel = np.ones((self.cfg.nms_window, self.cfg.nms_window), np.uint8)
        self.reset()

    def reset(self):
        self.prev_gray = None
        self.raw = np.empty((0, 2), np.float32)      # tracker state (LK chain, unfiltered)
        self.smooth = np.empty((0, 2), np.float32)   # One Euro output (display only)
        self.vel = np.empty((0, 2), np.float32)      # One Euro velocity state
        self.ids = np.empty(0, np.int64)
        self.age = np.empty(0, np.int32)
        self.next_id = 0
        self.frame_idx = 0
        self.t_prev = None
        self.dead = []                                # (x, y, expiry_frame) recent deaths

    # ---- helpers --------------------------------------------------------------
    def _subset(self, idx):
        self.raw = self.raw[idx]
        self.smooth = self.smooth[idx]
        self.vel = self.vel[idx]
        self.ids = self.ids[idx]
        self.age = self.age[idx]

    # ---- main entry point --------------------------------------------------------
    def update(self, gray, t):
        self.frame_idx += 1
        dt = 1.0 / 30.0 if self.t_prev is None else float(np.clip(t - self.t_prev, 1e-3, 0.25))
        self.t_prev = t
        self.dead = [d for d in self.dead if d[2] > self.frame_idx]

        score = min_eigenvalue_map(gray)
        local_max = cv2.dilate(score, self._nms_kernel)

        if len(self.raw) and self.prev_gray is not None:
            self._track_and_cull(gray, local_max, dt)
        self._refill(gray, score, local_max)

        self.prev_gray = gray
        return self.smooth, self.age, self.ids

    # ---- steps 2-4: track, cull, smooth ---------------------------------------------
    def _track_and_cull(self, gray, local_max, dt):
        cfg = self.cfg
        h, w = gray.shape
        lk = dict(winSize=cfg.lk_win, maxLevel=cfg.lk_levels, criteria=cfg.lk_criteria)

        p0 = self.raw.reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **lk)
        p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **lk)

        p1 = p1.reshape(-1, 2)
        fb_err = np.linalg.norm(p0_back.reshape(-1, 2) - self.raw, axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < cfg.fb_thresh)
        ok &= np.isfinite(p1).all(axis=1)
        p1 = np.nan_to_num(p1)

        m = cfg.edge_margin
        ok &= (p1[:, 0] >= m) & (p1[:, 0] <= w - 1 - m) & (p1[:, 1] >= m) & (p1[:, 1] <= h - 1 - m)

        # Hysteresis: is there still a corner within the NMS window around the point?
        xi = np.clip(np.rint(p1[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(p1[:, 1]).astype(int), 0, h - 1)
        ok &= local_max[yi, xi] >= cfg.keep_thresh

        # remember where tracks died so we don't instantly re-seed the same spot
        expiry = self.frame_idx + cfg.cooldown_frames
        for i in np.flatnonzero(~ok):
            self.dead.append((float(self.raw[i, 0]), float(self.raw[i, 1]), expiry))

        idx = np.flatnonzero(ok)
        new_raw = p1[idx].astype(np.float32)
        self._subset(idx)
        self.raw = new_raw
        self.smooth, self.vel = one_euro_step(
            self.raw, self.smooth, self.vel, dt,
            cfg.oe_min_cutoff, cfg.oe_beta, cfg.oe_d_cutoff)
        self.age = self.age + 1
        self._dedupe()

    def _dedupe(self):
        """Two tracks that converged onto the same feature: keep the older one."""
        n = len(self.raw)
        if n < 2:
            return
        keep = []
        for i in np.argsort(-self.age, kind="stable"):
            if all(np.hypot(*(self.raw[i] - self.raw[j])) >= self.cfg.merge_dist for j in keep):
                keep.append(int(i))
        if len(keep) < n:
            self._subset(np.sort(keep))

    # ---- step 5: refill -----------------------------------------------------------------
    def _refill(self, gray, score, local_max):
        cfg = self.cfg
        n_need = cfg.n_points - len(self.raw)
        if n_need <= 0:
            return
        h, w = score.shape

        # free-space mask: keep new candidates away from live tracks and recent deaths
        excl = np.zeros((h, w), np.uint8)
        for x, y in self.raw:
            cv2.circle(excl, (int(round(x)), int(round(y))), cfg.min_dist, 1, -1)
        for x, y, _ in self.dead:
            cv2.circle(excl, (int(round(x)), int(round(y))), cfg.min_dist // 2, 1, -1)

        cand_xy, cand_sc = build_candidate_pool(score, local_max, cfg.admit_thresh, excl, cfg)
        sel = anms_select(cand_xy, cand_sc, n_need, self.raw, cfg.min_dist,
                          cfg.c_robust, diag=np.hypot(w, h))
        if len(sel) == 0:
            return

        new = self._refine_subpixel(gray, cand_xy[sel].astype(np.float32))
        n_new = len(new)
        self.raw = np.vstack([self.raw, new]).astype(np.float32)
        self.smooth = np.vstack([self.smooth, new]).astype(np.float32)
        self.vel = np.vstack([self.vel, np.zeros((n_new, 2), np.float32)])
        self.ids = np.concatenate([self.ids, np.arange(self.next_id, self.next_id + n_new)])
        self.age = np.concatenate([self.age, np.zeros(n_new, np.int32)])
        self.next_id += n_new

    @staticmethod
    def _refine_subpixel(gray, pts):
        """Sub-pixel corner refinement; reverts any point that wanders > 2 px."""
        p = pts.reshape(-1, 1, 2).copy()
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 0.03)
        cv2.cornerSubPix(gray, p, (3, 3), (-1, -1), crit)
        p = p.reshape(-1, 2)
        bad = np.linalg.norm(p - pts, axis=1) > 2.0
        p[bad] = pts[bad]
        return p


# =============================================================================
# Drawing
# =============================================================================
YOUNG_FRAMES = 8   # points younger than this are drawn orange so you can see refills happen


def draw_points(img, pts, ages=None):
    for k, (x, y) in enumerate(pts):
        young = ages is not None and ages[k] < YOUNG_FRAMES
        color = (0, 165, 255) if young else (0, 255, 0)      # BGR: orange / green
        cv2.circle(img, (int(round(x)), int(round(y))), 5, color, -1)


# =============================================================================
# Demo application
# =============================================================================
def main():
    import torch
    from depth_anything_v2.dpt import DepthAnythingV2

    # 1. Set up device for Apple Silicon Mac
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load Depth Anything V2 Model (Using Small 'vits' model for real-time webcam speed)
    encoder = 'vits'
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    }

    model = DepthAnythingV2(**model_configs[encoder])
    model.load_state_dict(torch.load(f'depth_anything_v2_{encoder}.pth', map_location='cpu'))
    model = model.to(device).eval()

    # 3. Mouse tracking
    mouse = {"x": 0, "y": 0}

    def mouse_callback(event, x, y, flags, param):
        mouse["x"], mouse["y"] = x, y

    current_depth_val = 0.0

    # Initialize Webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    window_name = 'Depth Anything V2 - Live Webcam & Depth'
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    tracker = StableInterestPoints(TrackerConfig())
    use_stable = True
    fps = 0.0
    t_last = time.perf_counter()

    print("Webcam started successfully! Keys: q = quit, m = toggle STABLE/LEGACY, r = reset points.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from webcam.")
            break

        h, w, _ = frame.shape
        now = time.perf_counter()
        inst_fps = 1.0 / max(now - t_last, 1e-6)
        fps = inst_fps if fps == 0.0 else 0.9 * fps + 0.1 * inst_fps
        t_last = now

        # Run Depth Anything V2 inference on the frame
        with torch.no_grad():
            depth = model.infer_image(frame, input_size=308)  # Returns raw HxW numpy array

        # Normalize depth map for visual colormapping
        depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth_vis = (depth_normalized * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
        depth_colored = cv2.resize(depth_colored, (w, h))

        # === INTEREST POINTS ===
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if use_stable:
            pts, ages, _ids = tracker.update(gray_frame, now)
        else:
            pts, ages = get_camera_interest_points(gray_frame, max_points=35), None

        # Indicate the interest points on both the RGB frame and the colored depth map
        draw_points(frame, pts, ages)
        draw_points(depth_colored, pts, ages)

        # Combine side-by-side: [Webcam Frame | Depth Map Visualization]
        combined_view = np.hstack((frame, depth_colored))
        total_width = w * 2

        mouse_x, mouse_y = mouse["x"], mouse["y"]

        # Map mouse coordinates to read depth value if hovering over the depth map panel (right side)
        if 0 <= mouse_x < total_width and 0 <= mouse_y < h:
            if mouse_x >= w:
                det_x = int((mouse_x - w) * depth.shape[1] / w)
                det_y = int(mouse_y * depth.shape[0] / h)
                if 0 <= det_x < depth.shape[1] and 0 <= det_y < depth.shape[0]:
                    current_depth_val = depth[det_y, det_x]
            else:
                current_depth_val = 0.0  # Hovering over the live webcam side

        # 4. Display floating text and unit indicator over the cursor
        # Note: Standard Depth Anything V2 models output relative/inverse depth values
        unit_label = " units (Rel)"
        text = f"Depth: {current_depth_val:.2f}{unit_label}"

        text_pos = (mouse_x + 15, mouse_y - 15)
        cv2.putText(combined_view, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(combined_view, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(combined_view, (mouse_x, mouse_y), 5, (0, 255, 0), -1)

        # HUD
        hud = f"[{'STABLE' if use_stable else 'LEGACY'}] pts:{len(pts)}  fps:{fps:.0f}"
        cv2.putText(combined_view, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(combined_view, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(window_name, combined_view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            use_stable = not use_stable
            tracker.reset()
        elif key == ord('r'):
            tracker.reset()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
