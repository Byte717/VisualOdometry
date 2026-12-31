"""Per-photo distillation target from teacher label records (NEXTGEN X38; data contract PROJECT_CONTEXT/plans/NEXTGEN/SHARD_FORMAT.md).

Input: `labels` = {'<teacher>_<cam>': {'logd': HxW natural log of metric axial depth (m), 'valid': HxW bool, 'own_mask': 0/1, 'fov_x': degrees}},
cam in {U, K}. own_mask = 1: the teacher's own validity mask made `valid` (MoGe family); 0: `valid` is only finite and < 1000 m (UniDepthV2,
UniK3D), so such a teacher reports sky as valid geometry.
Output (`build_target`): one log-depth map, its valid set, a negative (no-geometry) set for the mask head, one horizontal FOV, and provenance.

Notation. T = teachers used for this photo; v_t(p) = 1 if pixel p is valid for teacher t; L_t(p) = logd_t(p); M = teachers of T with
own_mask = 1 (plus `mask_teachers`, used only for validity).
  Gate             G(p) = OR_{t in M} v_t(p): a pixel is geometry only if at least one teacher with its own mask accepts it. Teachers
                   without a mask can never validate a pixel alone; with no mask-bearing teacher at all the photo gives no target (None).
  Scale set S:     pixels valid for every teacher in T, within G (if |S| < min_common: pixels valid for >= k teachers, within G).
  Per-teacher log-scale  m_t = median{ L_t(p) : p in S, v_t(p) }.
  Consensus log-scale    m   = (1/|T|) sum_t m_t.
  Consensus shape        s(p) = (1/|T_p|) sum_{t in T_p} (L_t(p) - m_t),  T_p = {t : v_t(p)}.
  Target                 L(p) = s(p) + m on V = {p : |T_p| >= k} AND G(p).
Where every teacher is valid, L(p) is the plain per-pixel mean of the L_t(p); the m_t only matter where a subset of teachers is valid,
so a pixel seen by a large-scale teacher alone is not pulled toward that teacher's scale.

Modes
  single:<t>   L = L_t on v_t (and G when t has no own mask); negatives ~v_t (own mask) or ~G.
  consensus    as above; negatives ~G.
  random       one teacher r per call, drawn from T by a generator seeded with (seed, epoch, key); L = L_r on v_r AND G; negatives ~G.
  factorised   shape of one random teacher r, consensus scale: L = L_r - m_r + m on v_r AND G; negatives ~G.
  privileged   flag, any mode: a teacher's K label (depth predicted with the EXIF focal given) replaces its U label where present.
Focal target (log tan(fov/2), averaged over the mode's focal set: single t / random r / all of T otherwise):
  focal_from 'U' (default): each teacher's U-label fov_x, so a privileged (K) depth target does not carry the EXIF focal in through the
  K labels (H2 is separated from H4); 'selected': the fov_x of the selected label (= the EXIF value for K labels).
  use_exif and fov_x_exif present: fov_x_exif (focal_src 'exif').

Worked example (3 teachers A, B, C, all with own masks; 2 pixels p1, p2; k = 2; min_common = 1; consensus mode)
  L_A = [0.0, 1.0], L_B = [0.2, 1.4], L_C = [-0.1, invalid];  fov A 60, B 50, C 70 degrees; no EXIF.
  G = [1, 1].  S = {p1} (only pixel valid for all three).  m_A = 0.0, m_B = 0.2, m_C = -0.1;  m = 0.1/3 = 0.033333.
  p1: shapes A 0, B 0, C 0 -> s = 0        -> L(p1) = 0.033333 (= mean of 0.0, 0.2, -0.1).
  p2: T_p = {A, B} (2 >= k): shapes A 1.0, B 1.2 -> s = 1.1 -> L(p2) = 1.133333  (the naive mean of A and B would be 1.2).
  Focal: log tan(fov/2) = -0.549306, -0.762910, -0.356379; mean -0.556198 -> fov_x = 59.6586 degrees.
  factorised with r = B: L = L_B - 0.2 + 0.033333 = [0.033333, 1.233333], valid = v_B.
  With fov_x_exif = 65 and use_exif: fov_x = 65, focal_src = 'exif'.
  Sky: add U1, U2 without own masks, both at log 300 m on p2, and let A and B reject p2 too: count(p2) = 2 >= k but G(p2) = 0, so p2 is
  not valid and is a negative.
"""
from __future__ import annotations

import math
import zlib
from typing import Dict, List, Optional

import numpy as np

MODES = ('single', 'consensus', 'random', 'factorised')


def parse_mode(mode: str):
    name, _, teacher = mode.partition(':')
    if name not in MODES or (name == 'single') != bool(teacher):
        raise ValueError(f'bad target mode {mode!r}: one of single:<teacher>, consensus, random, factorised')
    return name, teacher or None


def log_tan_half(fov_deg: float) -> float:
    return math.log(math.tan(math.radians(float(fov_deg)) / 2))


def fov_from_log_tan_half(x: float) -> float:
    return math.degrees(2 * math.atan(math.exp(x)))


def resize_masked(logd: np.ndarray, valid: np.ndarray, hw) -> tuple:
    """Bilinear resize of log depth with invalid pixels excluded (resize(L*v)/resize(v)); valid where every contributing pixel is valid."""
    import torch
    import torch.nn.functional as F
    if tuple(logd.shape) == tuple(hw):
        return logd, valid
    v = torch.from_numpy(valid.astype(np.float32))[None, None]
    num = F.interpolate(torch.from_numpy(np.where(valid, logd, 0).astype(np.float32))[None, None], size=tuple(hw), mode='bilinear', align_corners=False)
    den = F.interpolate(v, size=tuple(hw), mode='bilinear', align_corners=False)
    ok = (den > 0.999)[0, 0].numpy()
    out = torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num))[0, 0].numpy()
    return np.where(ok, out, 0).astype(np.float32), ok


def select_labels(labels: Dict[str, dict], teachers: List[str], privileged: bool, shape=None) -> Dict[str, dict]:
    """{teacher: {'logd', 'valid', 'fov_x', 'fov_u', 'cam', 'own_mask'}} for the teachers with a usable label; K replaces U when
    privileged and present; fov_u = the U label's fov_x (None without a U label). Maps are brought to one shape."""
    out = {}
    for t in teachers:
        rec, cam = (labels.get(f'{t}_K'), 'K') if privileged else (None, 'K')
        if rec is None:
            rec, cam = labels.get(f'{t}_U'), 'U'
        if rec is None:
            continue
        if 'own_mask' not in rec:
            raise KeyError(f'label {t}_{cam} has no own_mask (SHARD_FORMAT v1)')
        logd = np.asarray(rec['logd'], np.float32)
        valid = np.asarray(rec['valid']).astype(bool) & np.isfinite(logd)
        fov = float(rec['fov_x'])
        if not valid.any() or not (0 < fov < 180):
            continue
        if shape is None:
            shape = logd.shape
        elif logd.shape != shape:
            logd, valid = resize_masked(logd, valid, shape)
        u = labels.get(f'{t}_U')
        out[t] = dict(logd=logd, valid=valid, fov_x=fov, fov_u=float(u['fov_x']) if u is not None else None, cam=cam, own_mask=bool(int(rec['own_mask'])))
    return out


def _rng(seed: int, epoch: int, key: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, int(epoch) & 0xFFFFFFFF, zlib.crc32(key.encode())])


def log_scales(sel: Dict[str, dict], k: int, min_common: int, gate: np.ndarray) -> Dict[str, float]:
    names = sorted(sel)
    count = sum(sel[t]['valid'].astype(np.int32) for t in names)
    common = (count == len(names)) & gate
    if common.sum() < min_common:
        common = (count >= k) & gate
    m = {}
    for t in names:
        px = sel[t]['logd'][common & sel[t]['valid']]
        if px.size:
            m[t] = float(np.median(px))
    return m


def _focal(sel: Dict[str, dict], names: List[str], focal_from: str):
    fovs, src = [], []
    for t in names:
        f = sel[t]['fov_u'] if focal_from == 'U' and sel[t]['fov_u'] is not None else sel[t]['fov_x']
        fovs.append(log_tan_half(f)); src.append('U' if focal_from == 'U' and sel[t]['fov_u'] is not None else sel[t]['cam'])
    return float(np.mean(fovs)), src


def build_target(labels: Dict[str, dict], mode: str, teachers: List[str], k: int = 2, privileged: bool = False,
                 fov_x_exif: Optional[float] = None, use_exif: bool = False, epoch: int = 0, key: str = '', seed: int = 0,
                 min_common: int = 64, focal_from: str = 'U', mask_teachers=()) -> Optional[dict]:
    """Target for one photo, or None when no usable label or no mask-bearing teacher can validate it. Maps keep the label resolution."""
    if focal_from not in ('U', 'selected'):
        raise ValueError(f'focal_from {focal_from!r}')
    name, single = parse_mode(mode)
    sel = select_labels(labels, [single] if single else list(teachers), privileged)
    if not sel:
        return None
    shape = next(iter(sel.values()))['logd'].shape
    extra = select_labels(labels, [t for t in mask_teachers if t not in sel], privileged, shape)
    gaters = [s['valid'] for s in list(sel.values()) + list(extra.values()) if s['own_mask']]
    gate = np.logical_or.reduce(gaters) if gaters else None
    names = sorted(sel)
    rec = dict(mode=mode, teachers_used=[f'{t}_{sel[t]["cam"]}' for t in names], n_teachers=len(names),
               mask_teachers=sorted(f'{t}_{s["cam"]}' for t, s in {**sel, **extra}.items() if s['own_mask']))
    pick = None
    if name == 'single':
        pick = single
    elif name in ('random', 'factorised'):
        pick = names[int(_rng(seed, epoch, key).integers(len(names)))]
    if gate is None:
        return None                                              # only teachers without a mask: nothing can be validated
    if name in ('single', 'random'):
        t = sel[pick]
        if name == 'single' and t['own_mask']:
            valid, neg = t['valid'], ~t['valid']
        else:
            valid, neg = t['valid'] & gate, ~gate
        if not valid.any():
            return None
        rec['log_scale'] = float(np.median(t['logd'][valid]))
        fov_log, fsrc = _focal(sel, [pick], focal_from)
        src = f'teacher:{pick}_{fsrc[0]}'
    else:
        k_eff = max(1, min(int(k), len(names)))
        m = log_scales(sel, k_eff, min_common, gate)
        names = [t for t in names if t in m]
        if not names:
            return None
        scale = float(np.mean([m[t] for t in names]))
        count = sum(sel[t]['valid'].astype(np.int32) for t in names)
        if name == 'consensus':
            num = sum(np.where(sel[t]['valid'], sel[t]['logd'] - m[t], 0.0) for t in names)
            valid = (count >= k_eff) & gate
            logd = np.where(valid, num / np.maximum(count, 1) + scale, 0.0).astype(np.float32)
        else:
            if pick not in m:
                pick = names[0]
            t = sel[pick]
            valid = t['valid'] & gate
            logd = np.where(valid, t['logd'] - m[pick] + scale, 0.0).astype(np.float32)
        neg = ~gate
        rec['log_scale'] = scale
        rec['teacher_log_scales'] = {t: m[t] for t in names}
        fov_log, fsrc = _focal(sel, names, focal_from)
        src = 'teachers_' + ''.join(sorted(set(fsrc)))
    if name in ('single', 'random'):
        logd = np.where(valid, sel[pick]['logd'], 0.0).astype(np.float32)
    if pick is not None:
        rec['picked'] = f'{pick}_{sel[pick]["cam"]}'
    if use_exif and fov_x_exif is not None and 0 < float(fov_x_exif) < 180:
        fov_log, src = log_tan_half(fov_x_exif), 'exif'
    rec.update(logd=np.asarray(logd, np.float32), valid=np.asarray(valid, bool), neg=np.asarray(neg, bool) & ~np.asarray(valid, bool),
               fov_x=fov_from_log_tan_half(fov_log), focal_src=src)
    return rec
