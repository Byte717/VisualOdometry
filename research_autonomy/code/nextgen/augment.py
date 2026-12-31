"""View sampling (zoom, re-centring rotation, aspect, flip) and colour jitter with geometrically consistent targets (NEXTGEN X38).

Coordinates are normalised to the photo: u = x / W, v = y / H in [0, 1], pixel centres at (i + 0.5) / W (MoGe/utils3d convention).
Photo camera: pinhole, square pixels, principal point at the centre: fx_n = 1 / (2 tan(fov_x / 2)), fy_n = fx_n * W / H.

A view is a box (u0, v0, u1, v1) of the photo, seen by a virtual camera with the SAME pixel focal, the principal point at the centre of
the view, and the optical axis rotated onto the ray through the box centre (MoGe's own approach, moge/train/dataloader.py: the
perspective warp K_view R K_photo^-1). No target is ever sheared: the principal point of every view really is at its centre.
  rotation    R maps photo-camera coordinates to view coordinates and turns the box-centre ray c onto the optical axis (R c = z),
              the minimal rotation (no roll). A centred box gives R = I, i.e. a plain crop.
  intrinsics  fx_n' = fx_n / (u1 - u0), fy_n' = fy_n / (v1 - v0), centre (0.5, 0.5);  tan(fov_x' / 2) = tan(fov_x / 2) * (u1 - u0).
  sampling    view pixel ray r' = (x', y', 1) -> photo ray r = R^T r' -> photo pixel (0.5 + fx_n r_x / r_z, 0.5 + fy_n r_y / r_z).
  depth       axial depth in the view z' = z / r_z (z = the photo's axial depth along that ray), i.e. logd' = logd - log r_z.
              Depth is interpolated in disparity (1/z) like MoGe, which is exact on planes; with R = I depth values are unchanged.
  resize      normalised intrinsics and depth unchanged.     flip   maps mirrored; intrinsics unchanged (centred principal point).
If a rotated view would reach outside the photo, its centre is pulled halfway toward the photo centre (up to 8 times, then centred), so
views have no empty border. crop = 'centred' keeps every box centred (zoom, aspect and flip only).

View shape. Per optimizer step (shared by every micro-step and rank: equal work under DDP): area ~ U(image_area) and token count
(random.Random(f'num_tokens-{seed}-{step}').randint(*tokens), MoGe's seeding without the micro-step). Per micro-batch ('chunk' c of B
photos of similar aspect, train_student.MicroBatches): the view aspect a follows the photos: log a ~ U(max_j log a_j - log s,
min_j log a_j + log s) with s = aspect_spread (1.33), clipped to the allowed aspect range [0.5, 2], so every photo of the chunk is seen
within x/÷ 1.33 of its own aspect; a chunk whose photos span more than s^2 draws around its median aspect (logged as a mismatch).
width = sqrt(area a), height = sqrt(area / a), then the long side is capped at max_long_side (default 1.5 x label_long_side = 768 px for
512-px labels: pixels beyond that carry no label information).
Label stretch: label_upsample = view pixels / label pixels inside the box (alpha * label pixels). A view with label_upsample >
max_label_upsample (4) is rejected (train_student redraws up to 8 times, then uses the fallback: the centred, largest box of the view's
aspect = the whole photo when the aspects agree; counted per epoch). The zoom draw alpha ~ U(area_frac) is truncated below at
view pixels / (4 label pixels), which is the same distribution as rejection sampling on alpha without the wasted draws; rejection
remains for views whose aspect cannot fit so large a box.
Colour jitter: MoGe's 'jittering' ranges (brightness, contrast, saturation, gamma in [0.9, 1.1], hue in [-0.05, 0.05]).
"""
from __future__ import annotations

import math
import random
from typing import Dict

import numpy as np

DEFAULTS = dict(area_frac=[0.35, 1.0], aspect=[0.5, 2.0], image_area=[150000, 450000], max_long_side=None, label_long_side=512, max_long_ratio=1.5,
                max_label_upsample=4.0, redraws=8, min_valid_frac=0.05, aspect_spread=1.33, tokens=[1200, 3600], flip=0.5, jitter=True, crop='warp', max_offset=1.0)


def long_side_cap(c: dict) -> int:
    c = {**DEFAULTS, **c}
    return int(c['max_long_side'] or round(c['max_long_ratio'] * c['label_long_side']))


def step_params(seed: int, step: int, cfg: dict) -> Dict[str, float]:
    """{'area', 'tokens'} of one optimizer step, shared by all its micro-steps and ranks."""
    c = {**DEFAULTS, **cfg}
    return dict(area=random.Random(f'aspect_area-{seed}-{step}').uniform(*c['image_area']),
                tokens=int(random.Random(f'num_tokens-{seed}-{step}').randint(*c['tokens'])))


def view_aspect(seed: int, step: int, chunk: int, photo_aspects, cfg: dict):
    """(view aspect, matched) for one chunk: within x/÷ aspect_spread of every photo's aspect when that interval exists (matched), else
    around the chunk's median aspect; always inside the allowed range c['aspect']."""
    c = {**DEFAULTS, **cfg}
    la = np.log(np.asarray(photo_aspects, float))
    ls, (a0, a1) = math.log(float(c['aspect_spread'])), (math.log(c['aspect'][0]), math.log(c['aspect'][1]))
    lo, hi = max(float(la.max()) - ls, a0), min(float(la.min()) + ls, a1)
    matched = lo <= hi
    if not matched:
        m = float(np.median(la))
        lo, hi = max(m - ls, a0), min(m + ls, a1)
        lo, hi = (lo, hi) if lo <= hi else ((a0, a0) if m < a0 else (a1, a1))
    return math.exp(random.Random(f'view_aspect-{seed}-{step}-{chunk}').uniform(lo, hi)), matched


def view_shape(area: float, aspect: float, cfg: dict):
    """(height, width) of area pixels at this aspect, long side capped at long_side_cap(cfg)."""
    width, height = (area * aspect) ** 0.5, (area / aspect) ** 0.5
    cap = long_side_cap(cfg)
    if max(width, height) > cap:
        k = cap / max(width, height)
        width, height = width * k, height * k
    return max(int(height), 2), max(int(width), 2)


def sample_box(rng: np.random.Generator, W: int, H: int, aspect: float, area_frac=(0.35, 1.0), max_offset: float = 1.0, alpha_min: float = 0.0):
    """Box (u0, v0, u1, v1) of pixel aspect `aspect` (width/height) covering a fraction alpha ~ U(max(area_frac[0], alpha_min), area_frac[1])
    of the photo's area, reduced to the largest box of that aspect that fits when alpha does not. Returns (box, alpha, clamped)."""
    lo, hi = float(area_frac[0]), float(area_frac[1])
    lo = min(max(lo, float(alpha_min)), hi)
    alpha = float(rng.uniform(lo, hi))
    alpha_max = min(W / (H * aspect), H * aspect / W)
    clamped = alpha > alpha_max
    alpha = min(alpha, alpha_max)
    cw = min(1.0, math.sqrt(alpha * W * H * aspect) / W)
    ch = min(1.0, math.sqrt(alpha * W * H / aspect) / H)
    cx = 0.5 + float(rng.uniform(-1, 1)) * max_offset * (1 - cw) / 2
    cy = 0.5 + float(rng.uniform(-1, 1)) * max_offset * (1 - ch) / 2
    return (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2), alpha, clamped


def crop_fov(fov_x: float, u0: float, u1: float) -> float:
    return math.degrees(2 * math.atan(math.tan(math.radians(fov_x) / 2) * (u1 - u0)))


def crop_intrinsics(fov_x: float, W: int, H: int, box) -> np.ndarray:
    """Normalised 3x3 intrinsics of a view of the box (utils3d convention), principal point at the centre."""
    u0, v0, u1, v1 = box
    fx = 1 / (2 * math.tan(math.radians(fov_x) / 2))
    fy = fx * W / H
    return np.array([[fx / (u1 - u0), 0, 0.5], [0, fy / (v1 - v0), 0.5], [0, 0, 1]], np.float32)


def view_rotation(fov_x: float, W: int, H: int, box) -> np.ndarray:
    """Minimal rotation R (photo camera -> view camera) with R c = (0, 0, 1) for the unit ray c through the box centre."""
    fx = 1 / (2 * math.tan(math.radians(fov_x) / 2)); fy = fx * W / H
    u0, v0, u1, v1 = box
    c = np.array([((u0 + u1) / 2 - 0.5) / fx, ((v0 + v1) / 2 - 0.5) / fy, 1.0])
    c /= np.linalg.norm(c)
    axis = np.cross(c, [0.0, 0.0, 1.0])
    s = np.linalg.norm(axis)
    if s < 1e-12:
        return np.eye(3)
    axis /= s
    ang = math.atan2(s, c[2])
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * Kx + (1 - math.cos(ang)) * Kx @ Kx


def view_grid(fov_x: float, W: int, H: int, box, R: np.ndarray, out_hw):
    """(photo coordinates u, v of every view pixel centre, r_z) as float64 arrays of out_hw; r = R^T r'."""
    fx = 1 / (2 * math.tan(math.radians(fov_x) / 2)); fy = fx * W / H
    u0, v0, u1, v1 = box
    Hb, Wb = out_hw
    xs = ((np.arange(Wb) + 0.5) / Wb - 0.5) / (fx / (u1 - u0))
    ys = ((np.arange(Hb) + 0.5) / Hb - 0.5) / (fy / (v1 - v0))
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    r = np.stack([xx, yy, np.ones_like(xx)], -1) @ R          # rows: (R^T r')^T = r'^T R
    return 0.5 + fx * r[..., 0] / r[..., 2], 0.5 + fy * r[..., 1] / r[..., 2], r[..., 2]


def _corners_inside(fov_x, W, H, box, R) -> bool:
    u, v, rz = view_grid(fov_x, W, H, box, R, (2, 2))
    fx = 1 / (2 * math.tan(math.radians(fov_x) / 2)); fy = fx * W / H
    u0, v0, u1, v1 = box
    ex, ey = (u1 - u0) / 2, (v1 - v0) / 2                  # the 2x2 grid samples pixel centres; test the true corners
    cor = np.array([[[-ex, -ey], [ex, -ey]], [[-ex, ey], [ex, ey]]])
    r = np.concatenate([cor[..., :1] / fx, cor[..., 1:] / fy, np.ones((2, 2, 1))], -1) @ R
    us, vs = 0.5 + fx * r[..., 0] / r[..., 2], 0.5 + fy * r[..., 1] / r[..., 2]
    return bool((r[..., 2] > 0).all() and (us >= -1e-9).all() and (us <= 1 + 1e-9).all() and (vs >= -1e-9).all() and (vs <= 1 + 1e-9).all())


def sample_view(rng: np.random.Generator, fov_x: float, W: int, H: int, aspect: float, c: dict, alpha_min: float = 0.0):
    """(box, R, alpha, clamped, pulls): a box from sample_box and its re-centring rotation (crop 'warp'), or a centred box (crop 'centred')."""
    if c['crop'] not in ('warp', 'centred'):
        raise ValueError(f"crop {c['crop']!r}: 'warp' or 'centred'")
    box, alpha, clamped = sample_box(rng, W, H, aspect, c['area_frac'], c['max_offset'] if c['crop'] == 'warp' else 0.0, alpha_min)
    if c['crop'] == 'centred':
        return box, np.eye(3), alpha, clamped, 0
    u0, v0, u1, v1 = box
    cw, ch = u1 - u0, v1 - v0
    cx, cy = (u0 + u1) / 2, (v0 + v1) / 2
    for pulls in range(9):
        box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
        R = view_rotation(fov_x, W, H, box)
        if pulls == 8:
            box, R = (0.5 - cw / 2, 0.5 - ch / 2, 0.5 + cw / 2, 0.5 + ch / 2), np.eye(3)
            break
        if _corners_inside(fov_x, W, H, box, R):
            break
        cx, cy = 0.5 + (cx - 0.5) / 2, 0.5 + (cy - 0.5) / 2
    return box, R, alpha, clamped, pulls


def resample_maps(logd: np.ndarray, valid: np.ndarray, neg: np.ndarray, u: np.ndarray, v: np.ndarray, rz: np.ndarray):
    """Label maps (any resolution covering the whole photo) at photo coordinates (u, v). Depth: bilinear in disparity with invalid pixels
    excluded, valid where every contributing pixel is valid and inside the photo; converted to the view's axial depth (logd - log r_z).
    neg: nearest."""
    import torch
    import torch.nn.functional as F
    g = torch.from_numpy(np.stack([2 * u - 1, 2 * v - 1], -1)[None]).float()
    vt = torch.from_numpy(valid.astype(np.float32))[None, None]
    disp = torch.from_numpy(np.where(valid, np.exp(-np.where(valid, logd, 0).astype(np.float64)), 0).astype(np.float32))[None, None]
    num = F.grid_sample(disp, g, mode='bilinear', padding_mode='zeros', align_corners=False)[0, 0]
    den = F.grid_sample(vt, g, mode='bilinear', padding_mode='zeros', align_corners=False)[0, 0]
    ok = (den > 0.999) & (num > 0)
    out = torch.where(ok, -torch.log((num / den.clamp_min(1e-6)).clamp_min(1e-30)), torch.zeros_like(num)).double().numpy()
    out = np.where(ok.numpy(), out - np.log(rz), 0.0)
    n = F.grid_sample(torch.from_numpy(neg.astype(np.float32))[None, None], g, mode='nearest', padding_mode='zeros', align_corners=False)[0, 0] > 0.5
    return out.astype(np.float32), ok.numpy(), (n & ~ok).numpy()


def warp_image(image: np.ndarray, u: np.ndarray, v: np.ndarray, box, out_hw) -> np.ndarray:
    """Photo pixels at photo coordinates (u, v): an antialiased PIL pre-resize to about the view's scale, then bilinear sampling."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    H0, W0 = image.shape[:2]
    s = min(1.0, max(out_hw[1] / ((box[2] - box[0]) * W0), out_hw[0] / ((box[3] - box[1]) * H0)))
    src = image if s >= 0.999 else np.asarray(Image.fromarray(image).resize((max(2, round(W0 * s)), max(2, round(H0 * s))), Image.BILINEAR))
    g = torch.from_numpy(np.stack([2 * u - 1, 2 * v - 1], -1)[None]).float()
    x = torch.from_numpy(np.array(src)).permute(2, 0, 1)[None].float()
    y = F.grid_sample(x, g, mode='bilinear', padding_mode='border', align_corners=False)[0]
    return y.round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()


def colour_jitter(image_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    import torch
    import torchvision.transforms.functional as TF
    x = torch.from_numpy(np.ascontiguousarray(image_u8)).permute(2, 0, 1)
    x = TF.adjust_brightness(x, float(rng.uniform(0.9, 1.1)))
    x = TF.adjust_contrast(x, float(rng.uniform(0.9, 1.1)))
    x = TF.adjust_saturation(x, float(rng.uniform(0.9, 1.1)))
    x = TF.adjust_hue(x, float(rng.uniform(-0.05, 0.05)))
    x = TF.adjust_gamma(x, float(rng.uniform(0.9, 1.1)))
    return x.permute(1, 2, 0).numpy()


def apply(image: np.ndarray, target: dict, out_hw, rng: np.random.Generator, cfg: dict) -> dict:
    """image: HxWx3 uint8 photo; target: {'logd', 'valid', 'neg', 'fov_x'} covering the whole photo (any resolution).
    Returns the augmented view at out_hw = (height, width) with depth-consistent targets, the view's intrinsics, FOV and rotation R.
    A drawn view is rejected when its label stretch exceeds max_label_upsample or its valid share is below min_valid_frac; after
    1 + redraws draws the fallback is used (centred, largest box of the view's aspect; 'fallback': True). The image is warped once,
    for the accepted view. AssertionError if a drawn box stretches more than its geometric floor allows (a sampler bug)."""
    c = {**DEFAULTS, **cfg}
    H0, W0 = image.shape[:2]
    Hb, Wb = out_hw
    lh, lw = target['logd'].shape
    bound = float(c['max_label_upsample'] or math.inf)
    floor = Hb * Wb / max(1.0, min(W0 / (H0 * Wb / Hb), H0 * Wb / Hb / W0) * lh * lw)      # at the largest box of the view's aspect
    draws = 1 + int(c['redraws'])
    rej = {'stretch': 0, 'valid': 0}
    for k in range(draws + 1):
        fallback = k == draws
        cc = {**c, 'area_frac': [1.0, 1.0], 'crop': 'centred'} if fallback else c
        box, R, alpha, clamped, pulls = sample_view(rng, target['fov_x'], W0, H0, Wb / Hb, cc, Hb * Wb / (bound * lh * lw))
        u0, v0, u1, v1 = box
        upsample = Hb * Wb / max(1.0, (u1 - u0) * (v1 - v0) * lh * lw)
        if upsample > max(bound, floor) * (1 + 1e-6):
            raise AssertionError(f'label_upsample {upsample:.3f} > bound {bound} (floor {floor:.3f}): view {out_hw}, labels {(lh, lw)}, box {box}')
        if not fallback and upsample > bound * (1 + 1e-6):
            rej['stretch'] += 1
            continue
        u, v, rz = view_grid(target['fov_x'], W0, H0, box, R, out_hw)
        logd, valid, neg = resample_maps(target['logd'], target['valid'], target['neg'], u, v, rz)
        if not fallback and valid.mean() < float(c['min_valid_frac']):
            rej['valid'] += 1
            continue
        break
    flip = bool(rng.random() < c['flip'])
    img = warp_image(image, u, v, box, out_hw)
    if flip:
        img, logd, valid, neg = (np.ascontiguousarray(a[:, ::-1]) for a in (img, logd, valid, neg))
    if c['jitter']:
        img = colour_jitter(img, rng)
    return dict(image=np.array(img), logd=logd, valid=valid, neg=neg, intrinsics=crop_intrinsics(target['fov_x'], W0, H0, box),
                fov_x=crop_fov(target['fov_x'], u0, u1), box=box, R=R, flip=flip, area_frac=alpha, clamped=clamped, pulls=pulls,
                label_upsample=upsample, fallback=fallback, rejected_stretch=rej['stretch'], rejected_valid=rej['valid'])
