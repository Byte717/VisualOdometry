"""Deployable V6 prototype: frozen foundation -> constrained/LM geometry solve -> camera-aware scale head -> D = D0 exp(y_hat).

Nothing here reads ground truth. Equations (all logs natural):
  D0(u)   = (z(u) + t) * s(u)                       foundation depth with the solver's focal f and shift t (unknown camera) or the supplied intrinsics (known)
  x       = [log f, log f - log f_solver, log s_med, known_flag, log(W/H), t, valid_frac, mask_mean, nonpos_frac, mean log D0, std log D0, q05..q95 of log D0]
  p       = [class token, mean patch token] of the frozen encoder (fp16-rounded as in the cache)
  y_hat   = clip( mean_k head_k(standardise(x), standardise(p)), y_lo, y_hi )      (k = seeds)
  D       = D0 exp(y_hat)         (alpha = 0 reproduces the foundation exactly)
Checkpoint (torch .pt, weights only): head state dicts, standardiser statistics, clip bounds, config.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import cache as CA, data as D, foundations as FD, scale as S

TOKENS = {'A.vitb': 1800, 'A.vitl': 1800, 'foundationgeo': 1378}


def build_inputs(raw, mu, regime, K_fed=None):
    """Deployable geometry/visual inputs from one foundation pass and one solve (`mu` = Foundation.metric output)."""
    du = mu['depth']
    vu = mu['valid_model'] & torch.isfinite(du) & (du > 0)
    ld = torch.log(du[vu].clamp_min(1e-3))
    q = torch.quantile(ld[::max(1, len(ld) // 20000)], torch.tensor([.05, .25, .5, .75, .95])).numpy()
    h, w = raw['hw']
    log_f_used = math.log(mu['focal'])
    log_f_solver = log_f_used if regime == 'U' else None
    scale = float(raw['scale'][0])
    return {'log_f': log_f_used, 'scale': scale, 'shift': mu['shift'], 'valid_frac': float(vu.float().mean()), 'mask_mean': float(raw['mask'].mean()),
            'nonpos_frac': float((mu['z'] <= 0).float().mean()), 'logD_mean': float(ld.mean()), 'logD_std': float(ld.std()), 'q': [float(x) for x in q], 'hw': (h, w),
            'enc_cls': raw['enc_cls'].numpy().astype(np.float16).astype(np.float32), 'enc_mean': raw['enc_mean'].numpy().astype(np.float16).astype(np.float32)}


def feature_vector(inp, regime, log_f_solver):
    cols = [inp['log_f'], inp['log_f'] - log_f_solver, math.log(max(inp['scale'], 1e-3)), 1.0 if regime == 'K' else 0.0, math.log(inp['hw'][1] / inp['hw'][0]),
            inp['shift'], inp['valid_frac'], inp['mask_mean'], inp['nonpos_frac'], inp['logD_mean'], inp['logD_std']] + inp['q']
    return np.array(cols, np.float64)


class V6Estimator:
    def __init__(self, foundation, ckpt, device, regime='U', fm=None):
        self.regime = regime
        self.fm = fm if fm is not None else FD.load(foundation, device)
        self.name = foundation
        blob = torch.load(ckpt, map_location='cpu', weights_only=True)
        h = blob[regime]
        self.cfg = h['config']
        self.heads = []
        for sd in h['states']:
            m = S.GlobalHead(self.cfg['d_geo'], self.cfg['d_vis'], hidden=self.cfg['hidden'])
            m.load_state_dict(sd)
            self.heads.append(m.eval())
        self.mu_g, self.sd_g = np.array(h['geo_mu']), np.array(h['geo_sd'])
        self.mu_p, self.sd_p = np.array(h['vis_mu']), np.array(h['vis_sd'])
        self.y_lo, self.y_hi = h['y_lo'], h['y_hi']

    @torch.inference_mode()
    def correction(self, rgb_u8, K=None, solver='lm'):
        """Returns (log-scale correction y_hat, base solve dict, fed-grid depth D0 and corrected depth D). K=(fx,fy,cx,cy) of the ORIGINAL image (known camera)."""
        h, w = rgb_u8.shape[:2]
        img, Kf = CA.feed(rgb_u8, np.zeros((h, w)), K if K is not None else (1.0, 1.0, 0.0, 0.0))
        raw = self.fm.raw(img, TOKENS[self.name])
        mu_u = self.fm.metric(raw, None, solver)
        if self.regime == 'K':
            if K is None:
                raise ValueError('regime K needs intrinsics')
            mu = self.fm.metric(raw, Kf, solver)
        else:
            mu = mu_u
        inp = build_inputs(raw, mu_u, self.regime)          # statistics are always those of the unknown-camera base (as in the cache)
        inp['log_f'] = math.log(mu['focal'])
        x = feature_vector(inp, self.regime, math.log(mu_u['focal']))
        p = np.concatenate([inp['enc_cls'], inp['enc_mean']])
        zx = torch.from_numpy(((x - self.mu_g) / self.sd_g).astype(np.float32))[None]
        zp = torch.from_numpy(((p - self.mu_p) / self.sd_p).astype(np.float32))[None]
        y = float(np.mean([m(zx, zp)[0, 0].item() for m in self.heads]))
        y = float(np.clip(y, self.y_lo, self.y_hi))
        return y, mu, mu['depth'], mu['depth'] * math.exp(y)
