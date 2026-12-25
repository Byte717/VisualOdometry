"""X23 frames, RULES.md section 2. Every arm is built from one stored photo (the MoGe benchmark loader's reading, as in X17).
T and L are X17's own frames (research_autonomy/code/x17/steps.py `frames`, imported, not copied): T is the photo turned by the loader so that
the optical axis sits in the middle, L is the loader's turned 2:1 cut (750 x 375, fed with X17's Lp token count). Every other arm is made from T:
  SW  T, everything outside L's window replaced by the same region of the donor photo's T (same camera: next photo in cohort order from the same
      day and another drive; another day if none, flagged; a donor T of another size is resampled to T's size with PIL Lanczos, flagged)
  MI  T, outside the window replaced by the window's own pixels mirrored at its edges (numpy 'symmetric' mirror, edge pixel repeated)
  GR  T, outside the window set to the network's input mean (MoGe-2 encoder image_mean 0.485, 0.456, 0.406), so zero after normalisation;
      kept as float32 in 0..255 units so that the mean is exact
  ID  the SW code with the photo's own T as donor: must equal T bit for bit (gate G3); input only, not fed to the model (G2 change, 2026-12-24)
  HC  T cut in height to its middle rows, full width, the row count that makes its area nearest to L's area
  P2, P43   T padded at top and bottom by mirroring to width/height 2 and 4/3 (nearest whole row count)
  RC  T cut to L's window in T's pixels (754 x 375 on 2011_09_26), fed with the same tokens per pixel as T; description only since
      review round 1 (its pixels are T's, .55% smaller than L's, and its shape is 2.011, not L's 2.000)
  RL  T resampled onto L's exact pixel grid (gate G6, review round 1, R4): for every L pixel centre the ray through it, with L's
      intrinsics, is followed into T (both are the loader's turned camera of the same photo) and T is sampled there bilinearly; the about
      one row of L's view outside T at the top and the bottom takes T's edge row (content code 1). 750 x 375, L's K, L's tokens, L's truth;
      float32 in 0..255 units (no rounding to 8 bit)
Each frame carries: rgb, truth depth (0 = none), K (true pinhole intrinsics of the frame, pixels, corner convention: pixel (r, c) covers
[c, c+1) x [r, r+1), so its centre is (c+.5, r+.5)), tokens, pix2orig (for every frame pixel centre, the point of the original photo, same
convention, that the frame's camera ray through it hits: the loader's rotation recomputed with the loader's own utils3d calls), content codes
(0 the photo's own pixel at that ray, 1 photo pixels mirrored or repeated at an edge, 2 the donor's pixels, 3 the constant mean) and windows (x0, y0, w, h):
  'L' L's window, 'HC' HC's rows, 'whole' the region of T (the whole turned photo), 'full' the whole frame; absent where the frame lacks it.
usage: python x23_frames.py    (prints the frames of a synthetic 375 x 1242 photo; the tests are in x23_selftest.py)"""
import hashlib
import math
import sys

import x23_paths

x23_paths.setup()
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import steps as x17  # noqa: E402  X17's frame code (research_autonomy/code/x17/steps.py)
import utils3d_moge as utils3d  # noqa: E402

LONG = x17.LONG                                     # 3,600 image tokens, X17's level
ARMS = ('T', 'L', 'SW', 'MI', 'GR', 'ID', 'HC', 'P2', 'P43', 'RC', 'RL')   # ID is input only (G3; x23_run.PASS_ARMS are fed); a photo is complete when all its lines are (x23_run.complete)
FILLS = ('SW', 'MI', 'GR')
MEAN255 = np.array([0.485, 0.456, 0.406], np.float64)*255     # moge/model/modules/dinov2_encoder.py image_mean, in 0..255 units
OWN, MIRROR, DONOR, CONST = 0, 1, 2, 3


def photo_K(q):
    """The stored photo's own intrinsics in pixels (as X17: normalised x width, height)."""
    K = q['intrinsics'].astype(np.float64).copy(); H, W = q['image'].shape[:2]; K[0] *= W; K[1] *= H
    return K


def loader_rotation(q):
    """The loader's rotation R (moge/test/dataloader.py, _process_instance, lines 161-163): the ray through the photo's centre becomes the axis."""
    K = q['intrinsics']
    d = utils3d.np.unproject_cv(np.array([[0.5, 0.5]], dtype=np.float32), np.array([1.0], dtype=np.float32), intrinsics=K)[0]
    return utils3d.np.rotation_matrix_from_vectors(d, np.array([0, 0, 1], dtype=np.float32))


def pix2orig(q, K, hw, R=None):
    """For a frame of size hw = (h, w) with pixel intrinsics K whose camera is the loader's turned camera (rotation R of the photo's camera):
    the photo point (x, y), corner convention, hit by the ray through each frame pixel centre. The loader's homography (lines 198-201)."""
    R = loader_rotation(q) if R is None else R; h, w = hw; H, W = q['image'].shape[:2]
    kn = np.asarray(K, np.float64).copy(); kn[0] /= w; kn[1] /= h
    T = q['intrinsics'].astype(np.float64) @ np.linalg.inv(R.astype(np.float64)) @ np.linalg.inv(kn)
    uv = utils3d.np.uv_map(h, w).astype(np.float64)
    p = np.concatenate([uv, np.ones((h, w, 1))], -1) @ T.T
    return (p[..., :2]/(p[..., 2:3]+1e-12)*np.array([W, H])).astype(np.float32)


def nearest_even_split(total, part):
    """Split total - part into (before, after) with before = floor of half: the frame stays as centred as whole pixels allow."""
    d = total-part; return d//2, d-d//2


def window_in_T(KT, hwT, KL, hwL):
    """L's view inside T, as a whole-pixel rectangle (x0, y0, w, h) centred on T's optical centre: L's half extents in the turned camera
    plane (w_L/2/fx_L, h_L/2/fy_L) times T's focal, rounded so that both margins are equal."""
    H, W = hwT; h, w = hwL
    ww = (w/KL[0, 0])*KT[0, 0]; hh = (h/KL[1, 1])*KT[1, 1]
    ww = W-2*int(round((W-ww)/2)); hh = min(H, H-2*int(round((H-hh)/2)))
    return (W-ww)//2, (H-hh)//2, ww, hh


def hc_rows(hwT, area_L):
    """HC: the whole-row count nearest to L's area at T's width, and its first row (middle rows)."""
    H, W = hwT; hh = int(round(area_L/W)); hh = max(1, min(H, hh)); return nearest_even_split(H, hh)[0], hh


def pad_rows(hwT, aspect):
    """P2 / P43: total height nearest to width/aspect, and the rows added at top and bottom."""
    H, W = hwT; Hp = max(H, int(round(W/aspect))); return Hp, nearest_even_split(Hp, H)


def tokens_like_T(hw, hwT, base=LONG):
    """Same tokens per pixel as T at 3,600 tokens (X17's Lp rule: round(3600 x area / area of the whole photo; T has the photo's size))."""
    return int(round(base*hw[0]*hw[1]/(hwT[0]*hwT[1])))


def donor_index(entries, i):
    """SW donor for photo i: the next photo in cohort order (cyclic) from the same recording day and another drive; if none, the next photo
    of another drive on another day, flagged. Returns (j, 'same_day' | 'other_day')."""
    n = len(entries); day = entries[i]['scene'][:10]; drive = entries[i]['scene']
    order = [(i+k) % n for k in range(1, n)]
    for j in order:
        if entries[j]['scene'][:10] == day and entries[j]['scene'] != drive:
            return j, 'same_day'
    for j in order:
        if entries[j]['scene'] != drive:
            return j, 'other_day'
    raise ValueError('no donor photo of another drive')


def sides_mask(hw, win):
    x0, y0, w, h = win; m = np.ones(hw, bool); m[y0:y0+h, x0:x0+w] = False; return m


def replace_sides(T, donor, win):
    """SW and ID: T with every pixel outside the window taken from donor (same shape as T)."""
    assert donor.shape == T.shape and donor.dtype == T.dtype, (donor.shape, T.shape)
    out = T.copy(); s = sides_mask(T.shape[:2], win); out[s] = donor[s]; return out


def mirror_sides(T, win):
    x0, y0, w, h = win; H, W = T.shape[:2]; assert x0 <= w and W-x0-w <= w and y0 <= h and H-y0-h <= h, 'window too small to mirror'
    return np.pad(T[y0:y0+h, x0:x0+w], ((y0, H-y0-h), (x0, W-x0-w), (0, 0)), mode='symmetric')


def grey_sides(T, win):
    out = T.astype(np.float32); out[sides_mask(T.shape[:2], win)] = MEAN255.astype(np.float32); return out


def resample_to(img, hw):
    """A donor T of another size (other camera) brought to T's size: PIL Lanczos, as the loader resizes."""
    return np.array(Image.fromarray(img).resize((hw[1], hw[0]), Image.Resampling.LANCZOS))


def resample_on_L(T, KT, KL, hwL):
    """RL (gate G6): T resampled onto L's pixel grid. For L's pixel (r, c) the ray ((c+.5-cx_L)/fx_L, (r+.5-cy_L)/fy_L, 1) meets T at
    x = cx_T + fx_T (c+.5-cx_L)/fx_L, y likewise (corner convention); T is sampled there bilinearly, with the sample point clamped to T's
    outermost pixel centres (so the part of L's view outside T takes T's edge row or column). Returns (image float32 (h, w, 3) in 0..255
    units, bool (h, w) True where the sample point lies outside T's pixel centres)."""
    h, w = hwL; H, W = T.shape[:2]; KT = np.asarray(KT, np.float64); KL = np.asarray(KL, np.float64)
    c = np.arange(w)+.5; r = np.arange(h)+.5
    x = KT[0, 2]+KT[0, 0]*(c-KL[0, 2])/KL[0, 0]-.5; y = KT[1, 2]+KT[1, 1]*(r-KL[1, 2])/KL[1, 1]-.5     # index coordinates (centre of pixel i at i)
    out = ((x < 0) | (x > W-1))[None, :] | ((y < 0) | (y > H-1))[:, None]
    x = np.clip(x, 0, W-1); y = np.clip(y, 0, H-1); x0 = np.minimum(np.floor(x).astype(np.int64), W-2); y0 = np.minimum(np.floor(y).astype(np.int64), H-2)
    fx = (x-x0)[None, :, None]; fy = (y-y0)[:, None, None]; a = T.astype(np.float64)
    img = (a[y0][:, x0]*(1-fx)*(1-fy)+a[y0][:, x0+1]*fx*(1-fy)+a[y0+1][:, x0]*(1-fx)*fy+a[y0+1][:, x0+1]*fx*fy)
    return img.astype(np.float32), out


def frame(name, rgb, truth, K, tokens, p2o, content, windows, **extra):
    return dict(name=name, rgb=rgb, truth=truth, K=np.asarray(K, np.float64), tokens=int(tokens), pix2orig=p2o, content=content, windows={k: tuple(int(x) for x in v) for k, v in windows.items() if v is not None}, **extra)


def build(q, loader, donor=None):
    """All arms of RULES.md section 2 for one photo. q: the loader's _load_instance reading of the photo; loader: the X17 loader
    (EvalDataLoaderPipeline(KITTI, 750, 375)); donor: dict(T=<donor's X17 T image>, id=..., flag='same_day'|'other_day') or None (SW then
    not built). Returns {arm: frame dict} plus '_photo' (the photo's size, K, rgb sha256, the X17 frames W..S)."""
    fr = x17.frames(q, loader)                       # X17's frame code: W, T, C, L, S -> (rgb, truth, K)
    T, gT, KT = fr['T']; L, gL, KL = fr['L']; H, W = T.shape[:2]; hT = (H, W); R = loader_rotation(q)
    assert T.shape[:2] == q['image'].shape[:2]
    win = window_in_T(KT, hT, KL, L.shape[:2]); x0, y0, ww, hh = win
    pT = pix2orig(q, KT, hT, R); own = np.zeros(hT, np.uint8)
    y0h, nh = hc_rows(hT, L.shape[0]*L.shape[1])
    out = {}
    base = dict(L=win, HC=(0, y0h, W, nh), whole=(0, 0, W, H), full=(0, 0, W, H))
    out['T'] = frame('T', T, gT, KT, LONG, pT, own, base)
    out['L'] = frame('L', L, gL, KL, tokens_like_T(L.shape[:2], q['image'].shape[:2]), pix2orig(q, KL, L.shape[:2], R), np.zeros(L.shape[:2], np.uint8), dict(L=(0, 0, L.shape[1], L.shape[0]), full=(0, 0, L.shape[1], L.shape[0])))
    side = sides_mask(hT, win)
    if donor is not None:
        dT = donor['T']; resized = dT.shape != T.shape
        dT = resample_to(dT, hT) if resized else dT
        c = own.copy(); c[side] = DONOR
        out['SW'] = frame('SW', replace_sides(T, dT, win), gT, KT, LONG, pT, c, base, donor=donor.get('id'), donor_flag=donor.get('flag'), donor_resized=bool(resized))
    out['ID'] = frame('ID', replace_sides(T, T, win), gT, KT, LONG, pT, own, base, donor='own', donor_flag='own', donor_resized=False)
    c = own.copy(); c[side] = MIRROR; out['MI'] = frame('MI', mirror_sides(T, win), gT, KT, LONG, pT, c, base)
    c = own.copy(); c[side] = CONST; out['GR'] = frame('GR', grey_sides(T, win), gT, KT, LONG, pT, c, base)
    Kh = KT.copy(); Kh[1, 2] -= y0h
    out['HC'] = frame('HC', np.ascontiguousarray(T[y0h:y0h+nh]), gT[y0h:y0h+nh].copy(), Kh, tokens_like_T((nh, W), hT), pT[y0h:y0h+nh].copy(), own[y0h:y0h+nh].copy(),
                      dict(HC=(0, 0, W, nh), full=(0, 0, W, nh)), rows=(y0h, nh))
    for name, a in (('P2', 2.0), ('P43', 4/3)):
        Hp, (top, bot) = pad_rows(hT, a); Kp = KT.copy(); Kp[1, 2] += top
        c = np.full((Hp, W), MIRROR, np.uint8); c[top:top+H] = 0
        out[name] = frame(name, np.pad(T, ((top, bot), (0, 0), (0, 0)), mode='symmetric'), np.pad(gT, ((top, bot), (0, 0))), Kp, LONG, pix2orig(q, Kp, (Hp, W), R), c,
                          dict(L=(x0, y0+top, ww, hh), HC=(0, y0h+top, W, nh), whole=(0, top, W, H), full=(0, 0, W, Hp)), pad=(top, bot))
    Kr = KT.copy(); Kr[0, 2] -= x0; Kr[1, 2] -= y0
    out['RC'] = frame('RC', np.ascontiguousarray(T[y0:y0+hh, x0:x0+ww]), gT[y0:y0+hh, x0:x0+ww].copy(), Kr, tokens_like_T((hh, ww), hT), pT[y0:y0+hh, x0:x0+ww].copy(),
                      own[y0:y0+hh, x0:x0+ww].copy(), dict(L=(0, 0, ww, hh), full=(0, 0, ww, hh)))
    rl, edge = resample_on_L(T, KT, KL, L.shape[:2])
    out['RL'] = frame('RL', rl, gL.copy(), KL, out['L']['tokens'], out['L']['pix2orig'].copy(), np.where(edge, MIRROR, OWN).astype(np.uint8), dict(L=(0, 0, L.shape[1], L.shape[0]), full=(0, 0, L.shape[1], L.shape[0])))
    out['_photo'] = dict(hw=list(q['image'].shape[:2]), K=photo_K(q), sha256=hashlib.sha256(q['image'].tobytes()).hexdigest(), x17=fr, window=win, R=R)
    return out


def window_mask(f, name):
    """Boolean mask of a frame's window `name` (None if the frame has no such window)."""
    w = f['windows'].get(name)
    if w is None:
        return None
    m = np.zeros(f['rgb'].shape[:2], bool); x0, y0, ww, hh = w; m[y0:y0+hh, x0:x0+ww] = True; return m


def fov_deg(f):
    return math.degrees(2*math.atan(f['rgb'].shape[1]/(2*f['K'][0, 0])))


def synthetic_instance(seed=0, hw=(375, 1242), K=(721.5377197265625, 721.5377197265625, 609.559326171875, 172.85400390625), truth_share=.2, depth=None, rgb=None):
    """A made-up photo in the loader's _load_instance layout (KITTI 2011_09_26 calibration by default): image uint8, depth (nan -> 1 as the
    loader does), depth_mask, intrinsics normalised float32."""
    rng = np.random.default_rng(seed); H, W = hw; y, x = np.mgrid[:H, :W].astype(np.float64)
    if rgb is None:
        rgb = np.stack([128+90*np.sin(x/37+seed)*np.cos(y/23), 128+90*np.cos(x/53)*np.sin(y/41+seed), 128+60*np.sin((x+y)/29)], -1)
        rgb = np.clip(rgb+rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
    if depth is None:
        depth = 5+40*(1-y/H)+3*np.sin(x/80)
    d = np.where(rng.random(hw) < truth_share, depth, np.nan).astype(np.float32)
    k = np.array([[K[0]/W, 0, K[2]/W], [0, K[1]/H, K[3]/H], [0, 0, 1]], np.float32)
    return dict(filename=f'synthetic/{seed}', width=750, height=375, image=rgb, depth=np.nan_to_num(d, nan=1, posinf=1, neginf=1), depth_mask=np.isfinite(d), depth_mask_inf=np.isinf(d), intrinsics=k)


def synthetic_loader(width=750, height=375):
    """X17's loader object without its index file (only _process_instance is used): the attributes its __init__ would set with defaults."""
    import prep_mogeeval as pm
    L = pm.EvalDataLoaderPipeline.__new__(pm.EvalDataLoaderPipeline)
    L.width, L.height, L.drop_max_depth, L.depth_unit, L.has_sharp_boundary, L.max_segments, L.min_seg_area = width, height, 1000., None, False, 100, 1000
    L.segmentation_file = L.normal_file = L.local_mask_file = L.local_segmentation_file = None
    return L


def main(argc: int, *argv: str) -> int:
    q = synthetic_instance(1); L = synthetic_loader(); dq = synthetic_instance(2)
    dT = x17.frames(dq, L)['T'][0]; F = build(q, L, dict(T=dT, id='synthetic/2', flag='same_day'))
    print('cv2 stand-in active:', x23_paths.setup()['cv2_standin'], '| window of L in T (x0, y0, w, h):', F['_photo']['window'])
    for a in ARMS:
        f = F[a]; print(f"{a:4s} {str(f['rgb'].shape):16s} {str(f['rgb'].dtype):8s} tokens {f['tokens']:5d} fx {f['K'][0, 0]:8.3f} cx {f['K'][0, 2]:7.2f} cy {f['K'][1, 2]:7.2f} fov {fov_deg(f):6.2f} windows {f['windows']}")
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
