"""Validation during training and the shared metric code of the final evaluation.

Internal validation = scene-disjoint holdouts of the TRAINING caches (identical images to the V2 experiments).
It selects checkpoints. It is not an official benchmark result; ``evaluate.py`` runs the official splits.

Per split (raw metric depth unless named otherwise):
  abs_rel, rmse, d1                 the model output
  scale_bias / scale_spread         exp(mean per-image log(median pred / median gt)) - 1, and its std
  scale_err                         mean |log(median pred / median gt)|: global metric-scale error
  aligned_abs_rel                   after per-image median scaling: a DIAGNOSTIC of shape error only
  abs_rel_by_m                      per ground-truth distance band
  edge_abs_rel / edge_f1            depth-boundary accuracy (V2 boundary metrics)
  normal_err_deg / normal_11 / normal_30   surface consistency: normals of the predicted vs GT point cloud
  flip_consistency                  mean |log z - flip(log z(flipped image, flipped K))|: prediction stability
ScaleDepth / GeometryFormer:
  g_err                             |g - median(log z* - (r + s))|: global-scale estimate vs its robust target
  rel_aligned_abs_rel               r alone, median-aligned: is the relative branch a good shape model?
  local_abs                         mean |s(x)|; focal_sensitivity d log z / d log f at a fixed image (1 = ideal)
  pooled: corr(g, mean log z*), corr(g, log f) across all validation images (f is confounded with dataset)
GeometryFormer:
  gate_mean, gate_frac (w > 0.5), plane_valid_frac, token_entropy, active_tokens, normal_diversity_deg,
  surface_abs_rel / freeform_abs_rel (all valid pixels) and on gated pixels, normal_flip_deg (stability)
Uncertainty (if enabled): coverage at the 50% / 90% Laplace intervals, sparsification gain.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..v2.metrics import aligned_metrics, boundary_metrics, depth_metrics
from .config import SELECTION_CORE
from .geometry import angular_error_deg, flip_camera, normals_from_depth
from .losses import downsample_log, masked_median

DIST_BINS = (0.0, 2.0, 5.0, 10.0, 30.0, float('inf'))
FOCAL_PROBE = 1.15


def geomean(vals: list[float]) -> float:
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    if not vals:
        return float('inf')
    return math.exp(sum(math.log(max(v, 1e-6)) for v in vals) / len(vals))


def pearson(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.std() < 1e-9 or y.std() < 1e-9:
        return None
    return float(np.corrcoef(x, y)[0, 1])


class Acc:
    """Running sums -> means (each key averaged over the images that reported it)."""

    def __init__(self) -> None:
        self.s: dict[str, float] = {}
        self.n: dict[str, float] = {}

    def add(self, key: str, value, weight: float = 1.0) -> None:
        if value is None:
            return
        value = float(value)
        if not math.isfinite(value):
            return
        self.s[key] = self.s.get(key, 0.0) + value * weight
        self.n[key] = self.n.get(key, 0.0) + weight

    def mean(self, key: str):
        return self.s[key] / self.n[key] if self.n.get(key) else None


def run_model(model, rgb01: torch.Tensor, K, amp: bool, device):
    """Forward at the training pixel scale. Returns (out, (h, w), K_in, x, mask)."""
    x, Kin, mask, hw = model.prepare(rgb01, K)
    with torch.autocast(device.type, torch.bfloat16, enabled=amp):
        out = model(x, Kin, None, mask, hw)
    return out, hw, Kin, x, mask


def to_gt(t: torch.Tensor, hw: tuple[int, int], size: tuple[int, int]) -> torch.Tensor:
    t = t[..., :hw[0], :hw[1]].float()
    return t if tuple(t.shape[-2:]) == tuple(size) else F.interpolate(t, size, mode='bilinear', align_corners=False)


@torch.no_grad()
def evaluate_image(model, item: dict, device, amp: bool, acc: Acc, pooled: dict | None, probe: bool,
                   focal_probe: bool, flip_probe: bool) -> None:
    rgb = item['rgb'][None].to(device).float() / 255
    gt = item['depth'].to(device)[None].float()                       # (1, 1, H, W)
    mask = item['mask'].to(device)[None] & (gt > 0)
    size = tuple(gt.shape[-2:])
    K = item.get('camera')
    uses_cam = model.uses_camera
    out, hw, Kin, x, imask = run_model(model, rgb, K if uses_cam else None, amp, device)
    log_pred = to_gt(out['log_depth'], hw, size)
    pred = log_pred.exp()
    rows = depth_metrics(pred[:, 0], gt[:, 0], mask[:, 0])
    if not rows:
        return
    r = rows[0]
    acc.add('abs_rel', r['abs_rel'])
    acc.add('rmse', r['rmse'])
    acc.add('d1', r['d1'])
    acc.add('images', 1.0)
    al = aligned_metrics(pred[:, 0], gt[:, 0], mask[:, 0])
    if al:
        acc.add('aligned_abs_rel', al[0]['abs_rel'])
    m = mask[0, 0]
    ls = float(pred[0, 0][m].clamp_min(1e-6).median().log() - gt[0, 0][m].median().log())
    acc.add('log_scale', ls)
    acc.add('log_scale_sq', ls * ls)
    acc.add('scale_err', abs(ls))
    if probe:
        return
    rel = (pred[0, 0] - gt[0, 0]).abs() / gt[0, 0].clamp_min(1e-6)
    for b in range(len(DIST_BINS) - 1):
        mb = m & (gt[0, 0] >= DIST_BINS[b]) & (gt[0, 0] < DIST_BINS[b + 1])
        if mb.any():
            acc.add(f'bin{b}', float(rel[mb].mean()), float(mb.sum()))
    edges = boundary_metrics(pred[:, 0], gt[:, 0], mask[:, 0])
    if edges:
        acc.add('edge_abs_rel', edges[0]['edge_abs_rel'])
        acc.add('edge_f1', edges[0]['edge_f1'])
    if K is not None:
        Kt = torch.tensor([K], dtype=torch.float32, device=device)
        n_p, v_p = normals_from_depth(pred, Kt)
        n_g, v_g = normals_from_depth(gt, Kt, mask)
        both = (v_p & v_g)[0, 0]
        if both.sum() > 100:
            ang = angular_error_deg(n_p, n_g)[0][both]
            acc.add('normal_err_deg', float(ang.mean()))
            acc.add('normal_11', float((ang < 11.25).float().mean()))
            acc.add('normal_30', float((ang < 30).float().mean()))
    if flip_probe:
        Kf = None
        if uses_cam and Kin is not None:
            Kf = flip_camera(Kin, hw[1])
        if imask is None:
            xf = x.flip(-1)
        else:                                          # flip the image, then pad it the way prepare() does
            core = x[..., :hw[0], :hw[1]].flip(-1)
            ph, pw = x.shape[-2] - hw[0], x.shape[-1] - hw[1]
            xf = F.pad(core, (0, pw, 0, ph), mode='reflect' if (ph < hw[0] and pw < hw[1]) else 'replicate')
        with torch.autocast(device.type, torch.bfloat16, enabled=amp):
            of = model(xf, Kf, None, imask, hw)
        lf = of['log_depth'][..., :hw[0], :hw[1]].flip(-1)
        acc.add('flip_consistency', float((out['log_depth'][..., :hw[0], :hw[1]].float() - lf.float()).abs().mean()))
        if 'assign' in out:
            def pixel_normals(o):
                return torch.einsum('bmhw,bmc->bchw', o['assign'].float(), o['plane_normals'].float())
            vh, vw = math.ceil(hw[0] / 2), math.ceil(hw[1] / 2)
            n1 = pixel_normals(out)[..., :vh, :vw]
            n2 = pixel_normals(of)[..., :vh, :vw].flip(-1)
            n2 = torch.stack((-n2[:, 0], n2[:, 1], n2[:, 2]), 1)
            n1 = n1 / n1.norm(dim=1, keepdim=True).clamp_min(1e-6)
            n2 = n2 / n2.norm(dim=1, keepdim=True).clamp_min(1e-6)
            wsel = (out['gate'][..., :vh, :vw] > 0.3)[:, 0]
            if wsel.any():
                acc.add('normal_flip_deg', float(angular_error_deg(n1, n2)[wsel].mean()))
    g2 = m2 = None
    if uses_cam and 'global_log_scale' in out:
        # GT on the network's stride-2 grid (covering the padded input; padding is invalid)
        h2, w2 = out['rel_log_depth'].shape[-2:]
        gt_log = torch.where(mask, gt.clamp_min(1e-6).log(), torch.zeros_like(gt))
        Hp, Wp = x.shape[-2:]
        gl = torch.zeros(1, 1, Hp, Wp, device=device)
        gm = torch.zeros(1, 1, Hp, Wp, device=device, dtype=torch.bool)
        same = tuple(hw) == size
        gl[..., :hw[0], :hw[1]] = gt_log if same else F.interpolate(gt_log, hw, mode='nearest')
        gm[..., :hw[0], :hw[1]] = mask if same else F.interpolate(mask.float(), hw, mode='nearest').bool()
        g2, m2 = downsample_log(gl, gm, (h2, w2))
        g = float(out['global_log_scale'][0])
        shape = (out['rel_log_depth'] + out['local_log_scale']).float()
        target, has = masked_median(g2 - shape, m2)
        if bool(has[0]):
            acc.add('g_err', abs(g - float(target[0])))
            rel_al = (out['rel_log_depth'].float() + target[0]).exp()
            gt2 = g2.exp()
            acc.add('rel_aligned_abs_rel', float(((rel_al - gt2).abs() / gt2)[m2].mean()))
        acc.add('local_abs', float(out['local_log_scale'].abs().mean()))
        if pooled is not None and Kin is not None:
            pooled.setdefault('g', []).append(g)
            pooled.setdefault('gt_mean_log', []).append(float(gt_log[mask].mean()))
            pooled.setdefault('log_f', []).append(math.log(float(Kin[0, 0])))
        if focal_probe and Kin is not None:
            K2 = Kin.clone()
            K2[:, :2] *= FOCAL_PROBE
            with torch.autocast(device.type, torch.bfloat16, enabled=amp):
                o2 = model(x, K2, None, imask, hw)
            d = (o2['log_depth'] - out['log_depth'])[..., :hw[0], :hw[1]].float()
            acc.add('focal_sensitivity', float(d.median()) / math.log(FOCAL_PROBE))
            acc.add('focal_sensitivity_g', (float(o2['global_log_scale'][0]) - g) / math.log(FOCAL_PROBE))
    if 'assign' in out:
        vh, vw = math.ceil(hw[0] / 2), math.ceil(hw[1] / 2)              # unpadded part of the stride-2 grid
        A = out['assign'].float()[0][:, :vh, :vw]                       # (M, h, w)
        M = A.shape[0]
        w = out['gate'].float()[0, 0, :vh, :vw]
        acc.add('gate_mean', float(w.mean()))
        acc.add('gate_frac', float((w > 0.5).float().mean()))
        acc.add('plane_valid_frac', float(out['plane_valid'][..., :vh, :vw].float().mean()))
        usage = A.sum((1, 2)) / A.sum().clamp_min(1e-6)
        acc.add('token_entropy', float(-(usage * usage.clamp_min(1e-8).log()).sum() / math.log(M)))
        active = usage > 1.0 / (4 * M)
        acc.add('active_tokens', float(active.sum()))
        n = out['plane_normals'].float()[0][active]
        if n.shape[0] > 1:
            cos = (n @ n.T).clamp(-1, 1)
            iu = torch.triu_indices(n.shape[0], n.shape[0], 1, device=n.device)
            acc.add('normal_diversity_deg', float(torch.rad2deg(torch.acos(cos[iu[0], iu[1]])).mean()))
        if g2 is not None:                           # structured vs freeform error at stride 2, GT-valid pixels
            mv = m2 & out['surface_any_valid']
            if mv.any():
                gt2 = g2.exp()
                es = (out['surface_log_depth'].float().exp() - gt2).abs() / gt2
                ed = (out['direct_log_depth'].float().exp() - gt2).abs() / gt2
                acc.add('surface_abs_rel', float(es[mv].mean()))
                acc.add('freeform_abs_rel', float(ed[mv].mean()))
                sel = mv & (out['gate'] > 0.5)
                if sel.sum() > 50:
                    acc.add('surface_abs_rel_gated', float(es[sel].mean()))
                    acc.add('freeform_abs_rel_gated', float(ed[sel].mean()))
    if 'log_b' in out:
        b = to_gt(out['log_b'], hw, size).exp()[0, 0][m]
        d = (log_pred[0, 0][m] - gt[0, 0][m].clamp_min(1e-6).log()).abs()
        acc.add('unc_cov50', float((d <= b * math.log(2)).float().mean()))
        acc.add('unc_cov90', float((d <= b * math.log(10)).float().mean()))
        k = int(0.8 * d.numel())
        if k > 10:
            keep_u = torch.argsort(b)[:k]
            keep_o = torch.argsort(d)[:k]
            e_all, e_u, e_o = float(d.mean()), float(d[keep_u].mean()), float(d[keep_o].mean())
            if e_all - e_o > 1e-9:
                acc.add('unc_sparsification', (e_all - e_u) / (e_all - e_o))   # 1 = oracle, 0 = random


def summarise(acc: Acc, probe: bool) -> dict:
    c = acc.mean
    res = {'abs_rel': c('abs_rel'), 'rmse': c('rmse'), 'd1': c('d1'), 'images': int(acc.s.get('images', 0)),
           'aligned_abs_rel': c('aligned_abs_rel'), 'scale_err': c('scale_err')}
    ls = c('log_scale')
    if ls is not None:
        res['scale_bias'] = math.exp(ls) - 1
        res['scale_spread'] = math.sqrt(max(0.0, (c('log_scale_sq') or 0.0) - ls * ls))
    if probe:
        return res
    res['abs_rel_by_m'] = {f'{DIST_BINS[b]:g}-{DIST_BINS[b + 1]:g}': c(f'bin{b}') for b in range(len(DIST_BINS) - 1)
                           if c(f'bin{b}') is not None}
    for k in ('edge_abs_rel', 'edge_f1', 'normal_err_deg', 'normal_11', 'normal_30', 'flip_consistency', 'g_err',
              'rel_aligned_abs_rel', 'local_abs', 'focal_sensitivity', 'focal_sensitivity_g', 'gate_mean', 'gate_frac',
              'plane_valid_frac', 'token_entropy', 'active_tokens', 'normal_diversity_deg', 'surface_abs_rel',
              'freeform_abs_rel', 'surface_abs_rel_gated', 'freeform_abs_rel_gated', 'normal_flip_deg',
              'unc_cov50', 'unc_cov90', 'unc_sparsification'):
        v = c(k)
        if v is not None:
            res[k] = v
    return res


@torch.no_grad()
def validate(model, val_splits, probe_splits, device, amp: bool, stopper=None, short_side: int = 384,
             focal_images: int = 8, flip_images: int = 8) -> dict:
    from .data import ValDataset
    t0 = time.time()
    was_training = model.training
    model.eval()
    results, probes, pooled = {}, {}, {}
    for group, splits, is_probe in (('val', val_splits, False), ('probe', probe_splits, True)):
        for split in splits:
            ds = ValDataset(split, short_side)
            acc = Acc()
            for i in range(len(ds)):
                if stopper is not None and i % 16 == 0 and stopper():
                    model.train(was_training)
                    return {'aborted': True}
                item = ds[i]
                evaluate_image(model, item, device, amp, acc, None if is_probe else pooled, is_probe,
                               focal_probe=(not is_probe and i < focal_images), flip_probe=(not is_probe and i < flip_images))
            (probes if is_probe else results)[split.name] = summarise(acc, is_probe)
    model.train(was_training)
    out = {'splits': results, 'probe': probes, 'seconds': round(time.time() - t0, 1)}
    out['score'] = geomean([r['abs_rel'] for r in results.values() if r.get('images')])
    out['score_core'] = geomean([results[k]['abs_rel'] for k in SELECTION_CORE if k in results and results[k].get('images')])
    vals = [r['abs_rel'] for r in results.values() if r.get('images') and r['abs_rel'] is not None]
    out['score_mean'] = sum(vals) / len(vals) if vals else float('inf')
    if pooled.get('g'):
        out['pooled'] = {'corr_g_gt': pearson(pooled['g'], pooled['gt_mean_log']),
                         'corr_g_logf': pearson(pooled['g'], pooled['log_f']), 'images': len(pooled['g']),
                         'note': 'focal length is constant within a dataset, so corr(g, log f) is confounded with domain'}
    gaps = {}
    for name, p in probes.items():
        base = name[:-len('_train')]
        vs = [r for k, r in results.items() if k == base or k.startswith(base + '_')]
        if vs and p.get('abs_rel'):
            v = sum(r['abs_rel'] for r in vs) / len(vs)
            gaps[base] = {'train_abs_rel': p['abs_rel'], 'val_abs_rel': v, 'ratio': v / max(1e-6, p['abs_rel'])}
    out['generalisation_gap'] = gaps
    return out
