"""V6 foundation-model interface: one network pass -> camera-independent raw outputs -> metric depth for a chosen camera/solver.

Supported (Python 3.9 / MPS / CPU, FP32):
  * MoGe-2 family (A.vitl, A.vitb, and any V5/V4 export) through the V5 diagnostics hooks: D = (z + t) * s_m.
  * FoundationGeo v1.x (MIT; source clone patched for Python 3.9, see manifests/foundationgeo_py39_patch.json):
    D = (z + t) * S(u), S a per-pixel metric scale field.
Camera protocol: `K=None` solves focal and shift from the point map; `K=(fx,fy,cx,cy)` in fed-grid pixels fixes the focal through fx
(MoGe convention) and solves only the shift. `solver` selects MoGe's LM solver ('lm') or the feasibility-constrained solver ('robust').
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

from . import campaign as C

GRID = (4, 6)           # regional evidence grid (rows, cols) of pooled encoder tokens
PATCH_MOGE = {'A.vitl': 14, 'A.vitb': 14, 'foundationgeo': 16}


def setup_sources():
    """Pinned MoGe/utils3d (V5 campaign third_party) plus the patched FoundationGeo clone, without touching site-packages."""
    from depthModelMax.v5 import backend
    backend.add_pinned_moge(C.V5_CAMPAIGN)
    import utils3d_moge
    sys.modules.setdefault('utils3d', utils3d_moge)
    fg = str(C.SCRATCH / 'src' / 'FoundationGeo')
    if fg not in sys.path:
        sys.path.insert(0, fg)
    return backend


def tokens_for_area(area_px, patch):
    return max(1, int(round(area_px / (patch * patch))))


MATCHED_AREA = 1800 * 14 * 14      # internal pixel area of the V5 'common' protocol (ViT-L/B patch 14, 1800 tokens) = 352,800 px


def solve(points, mask, focal=None, solver='lm'):
    """points (1,H,W,3), mask (1,H,W) bool, focal (1,) or None -> (focal, shift) floats. May return NaN (robust solver, infeasible)."""
    if solver == 'lm':
        from moge.utils.geometry_torch import recover_focal_shift as fn
    elif solver == 'robust':
        from depthModelMax.v5.geometry import recover_focal_shift_robust as fn
    else:
        raise ValueError(solver)
    pts, m = points.detach().cpu(), mask.detach().cpu()
    if focal is None:
        f, t = fn(pts, m)
    else:
        f, t = fn(pts, m, focal=torch.as_tensor([float(focal)]))
    return float(f[0]), float(t[0])


def focal_from_K(K, h, w):
    from depthModelMax.v5.diagnostics import focal_from_fx
    return focal_from_fx(K[0], h, w)


class Foundation:
    name = 'base'
    patch = 14

    def raw(self, image, tokens):           # image (3,H,W) in [0,1] on self.device
        raise NotImplementedError

    def metric(self, raw, K=None, solver='lm', focal=None, scale_override=None):
        """Metric depth for the camera choice. Returns dict(depth (H,W) cpu, valid_raw, valid_model, focal, shift, z)."""
        h, w = raw['hw']
        mask = raw['mask'] > 0.5
        if focal is None and K is not None:
            focal = focal_from_K(K, h, w)
        f, t = solve(raw['points'], mask, focal, solver)
        if not math.isfinite(t):
            return {'depth': None, 'valid_raw': None, 'valid_model': None, 'focal': f, 'shift': t, 'z': None}
        z = raw['points'][0, ..., 2] + t
        s = raw['scale'] if scale_override is None else torch.as_tensor([float(scale_override)], device=z.device)
        if raw.get('scalefield') is not None and scale_override is None:
            depth = z * raw['scalefield'][0]
        else:
            depth = z * s[:, None, None][0]
        valid_raw = torch.isfinite(depth) & (depth > 0)
        return {'depth': depth.cpu(), 'valid_raw': valid_raw.cpu(), 'valid_model': (mask[0] & (z > 0) & torch.isfinite(depth)).cpu(),
                'focal': f, 'shift': t, 'z': z.cpu()}


class MoGe2(Foundation):
    def __init__(self, name, device):
        from depthModelMax.v5 import diagnostics as dg
        from depthModelMax.v6 import moge_loader
        self.name, self.device, self.patch = name, device, 14
        self.est, self.sha256 = moge_loader.load(name, device)
        self.student = dg.student_of(self.est)
        self.params = sum(p.numel() for p in self.student.base.parameters())
        self._enc = {}
        self.student.base.encoder.register_forward_hook(lambda m, i, o: self._enc.__setitem__('out', o))

    @torch.inference_mode()
    def raw(self, image, tokens):
        from depthModelMax.v5 import diagnostics as dg
        r = dg.raw_forward(self.student, image.to(self.device), tokens)
        r['scalefield'] = None
        feats, cls = self._enc.pop('out')               # encoder patch tokens (1,C,gh,gw) and class token (1,C)
        r['enc_grid'] = torch.nn.functional.adaptive_avg_pool2d(feats.float().cpu(), GRID).flatten(2).transpose(1, 2)[0]   # (GRID cells, C)
        r['enc_mean'] = feats.float().mean((2, 3))[0].cpu()
        r["enc_cls"] = cls.float()[0].cpu()
        return r


class FoundationGeo(Foundation):
    patch = 16

    def __init__(self, device, weights=None, name='foundationgeo'):
        setup_sources()
        from foundationgeo.model.v1 import FoundationGeo as FG
        weights = weights or (C.SCRATCH / 'weights' / 'FoundationGeo-1.1.pt')
        self.name, self.device = name, device
        self.sha256 = C.sha256_file(weights)
        self.model = FG.from_pretrained(weights).to(device).eval()
        self.params = sum(p.numel() for p in self.model.parameters())
        self._feat = {}
        self.model.head.register_forward_hook(lambda m, i, o: self._feat.__setitem__('hs', i[0]))

    @torch.inference_mode()
    def raw(self, image, tokens):
        img = image.to(self.device)[None]
        out = self.model.forward(img, tokens)
        sf = out['scalefield'][..., 0].float()
        feat, cls = self._feat.pop('hs')[-1]                          # last tapped layer: tokens (1,N,C), class token (1,C)
        H0, W0 = img.shape[-2:]
        fac = ((tokens * 16 ** 2) / (H0 * W0)) ** 0.5            # same resize rule as FoundationGeo.forward
        rh, rw = int(H0 * fac) // 16, int(W0 * fac) // 16
        assert rh * rw == feat.shape[1], (rh, rw, feat.shape)
        grid = feat.float().transpose(1, 2).reshape(1, -1, rh, rw)
        return {'enc_grid': torch.nn.functional.adaptive_avg_pool2d(grid.cpu(), GRID).flatten(2).transpose(1, 2)[0], 'enc_mean': grid.mean((2, 3))[0].cpu(),
                "enc_cls": cls.float()[0].cpu(), 'points': out['points'].float(), 'mask': out['mask'].float(), 'scale': sf.flatten(1).median(1).values,
                'scalefield': sf, 'hw': tuple(image.shape[-2:]), 'points_pre_delta': out['points_pre_delta'].float()}


class DepthPro2(Foundation):
    """Apple Depth Pro 2 (research-use licence). Predicts focal-normalised inverse depth w; D = f_px / (W w). f_px is the supplied
    focal (known camera) or the separate focal estimator's output (unknown camera). Native-resolution network: `tokens` is ignored."""
    patch = 16

    def __init__(self, device, size='L', name='depthpro2-l'):
        import types
        setup_sources()
        for extra in (C.SCRATCH / 'pylibs', C.SCRATCH / 'src' / 'ml-depth-pro-2' / 'src'):
            if str(extra) not in sys.path:
                sys.path.insert(0, str(extra))
        from safetensors.torch import load_file
        from depth_pro_2.model import DepthPro2 as DP2, PRESETS
        from depth_pro_2.network.fov import FOVEstimator
        cfg = PRESETS['depthpro2-' + size.lower()]
        self.name, self.device = name, device
        w = C.SCRATCH / 'weights'
        self.sha256 = C.sha256_file(w / f'DepthPro2-{size}.safetensors')
        m = DP2(backbone_preset=cfg.backbone_preset, reassembled_blocks=cfg.reassembled_blocks, cross_frame_blocks=cfg.cross_frame_blocks,
                dims_reassemble=cfg.dims_reassemble, dim_decoder=cfg.dim_decoder, fov=False, precision=torch.float32)
        m.load_state_dict(load_file(w / f'DepthPro2-{size}.safetensors'), strict=True)
        m.fov = FOVEstimator(torch.float32)
        m.fov.load_state_dict(load_file(w / 'DepthPro2-focal.safetensors'), strict=True)
        self.model = m.to(device).eval()
        self.params = sum(p.numel() for p in self.model.parameters())
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    @torch.inference_mode()
    def raw(self, image, tokens=None):
        x = (image.to(self.device) - self.mean) / self.std
        inv = self.model.predict_inverse_depth(x[None])[0]
        f_est = float(self.model.fov.focal_length_px(x[None]))
        h, w = image.shape[-2:]
        return {'inv': inv.float(), 'f_est_px': f_est, 'hw': (h, w), 'mask': torch.ones(1, h, w, device=self.device)}

    def metric(self, raw, K=None, solver=None, focal=None, scale_override=None):
        h, w = raw['hw']
        a = w / h
        if focal is not None:            # MoGe-convention focal -> pixel fx of this grid
            f_px = w * float(focal) * math.sqrt(1 + a * a) / (2 * a)
        else:
            f_px = float(K[0]) if K is not None else float(raw['f_est_px'])
        depth = f_px / (w * raw['inv'])
        valid = torch.isfinite(depth) & (depth > 0)
        depth = torch.where(valid, depth, torch.zeros_like(depth)).cpu()
        # MoGe-convention focal (relative to half the diagonal) of the focal actually used, for camera comparisons
        from depthModelMax.v5.diagnostics import focal_from_fx
        return {'depth': depth, 'valid_raw': valid.cpu(), 'valid_model': valid.cpu(), 'focal': focal_from_fx(f_px, h, w), 'shift': 0.0,
                'z': None, 'f_px': f_px}


def load(name, device):
    setup_sources()
    if name in ('A.vitl', 'A.vitb'):
        return MoGe2(name, device)
    if name == 'foundationgeo':
        return FoundationGeo(device)
    if name == 'depthpro2-l':
        return DepthPro2(device)
    raise ValueError(name)
