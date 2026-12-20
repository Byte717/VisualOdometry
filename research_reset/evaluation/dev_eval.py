"""Intermediate / final development evaluation on the scene-held-out `dev` split of the prepared corpus (the same identical protocol for every arm).

Per dev frame and zoom factor k in {1, 1.5, 2} (central crop of 1/k size resized back, K updated, depth unchanged = `DI.zoom`):
  * raw metric AbsRel under UNKNOWN intrinsics (U: the model's own FoV/shift recovery) and under KNOWN intrinsics (K: fov_x = ground truth),
  * log-scale error (median log pred/gt), scale-aligned AbsRel (shape),
  * zoom inconsistency |Delta| = median log( depth(zoomed view) / depth(original view) ) over the mutually valid pixels of the crop window (no ground truth).
Frames are the first `n` dev instances of each dataset by a fixed hash order, so every arm and every checkpoint sees the same frames.  Dev scenes are held out from
training WITHIN our six-dataset mixture: unseen scenes, but the same dataset families as MoGe-2's training data (INDEPENDENCE_AUDIT.md); preregistered unseen-family dev sets
(SUN RGB-D non-NYU, TUM, nuScenes) are NOT part of this module.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from research_reset.data import interface as DI
from research_reset.training import compat


def load_instance(root: Path, rel: str) -> DI.DepthSample:
    compat.install()
    import cv2
    from moge.utils.io import read_depth
    d = Path(root) / rel
    rgb = cv2.cvtColor(cv2.imread(str(d / 'image.jpg')), cv2.COLOR_BGR2RGB)
    dep = read_depth(d / 'depth.png')
    meta = json.loads((d / 'meta.json').read_text())
    h, w = dep.shape
    Kn = np.array(meta['intrinsics'], dtype=np.float64)
    K = DI.K_from_vector([Kn[0, 0] * w, Kn[1, 1] * h, Kn[0, 2] * w - 0.5, Kn[1, 2] * h - 0.5])
    valid = np.isfinite(dep) & (dep > 0)
    return DI.DepthSample(rgb=rgb, depth=np.where(valid, dep, 0).astype(np.float32), valid=valid, K=K, depth_type='planar', dataset=meta['dataset'], scene=meta['scene'],
                          sample_id=meta['sample_id'], split='dev', exposure='dev-heldout-scene', gt_source=meta.get('gt_source', ''))


def dev_frames(data_root: Path, datasets: List[str], n_per_dataset: int, seed: str = 'devframes1',
               exclude_groups=()) -> List[str]:
    excluded = set(exclude_groups)
    out = []
    for name in datasets:
        idx = Path(data_root) / name / '.index.dev.txt'
        if not idx.exists():
            continue
        rels = [l for l in idx.read_text().split() if l and f"{name}/{l.rsplit('/', 1)[0]}" not in excluded]
        rels = sorted(rels, key=lambda r: hashlib.sha256(f'{seed}:{name}:{r}'.encode()).hexdigest())[:n_per_dataset]
        out += [f'{name}/{r}' for r in rels]
    return out


def _prep(s: DI.DepthSample, max_area: int):
    import cv2
    h, w = s.hw
    f = min(1.0, math.sqrt(max_area / (h * w)))
    if f < 1:
        s = DI.resize(s, int(round(h * f)), int(round(w * f)))
    return s


@torch.no_grad()
def _infer(model, s: DI.DepthSample, tokens: int, device, fov_x=None, use_fp16=False):
    t = torch.from_numpy(s.rgb).permute(2, 0, 1).float().div(255).to(device)
    o = model.infer(t, num_tokens=tokens, fov_x=fov_x, use_fp16=use_fp16)
    return o['depth'].float().cpu().numpy(), o['intrinsics'].float().cpu().numpy()


def _metrics(pred, s: DI.DepthSample) -> Optional[Dict]:
    m = s.valid & np.isfinite(pred) & (pred > 0)
    if m.sum() < 50:
        return None
    p, g = pred[m].astype(np.float64), s.depth[m].astype(np.float64)
    ls = float(np.median(np.log(p / g)))
    return {'abs_rel': float(np.mean(np.abs(p - g) / g)), 'abs_rel_scale_aligned': float(np.mean(np.abs(p * math.exp(-ls) - g) / g)), 'log_scale': ls,
            'coverage': float(m.sum() / s.valid.sum())}


def evaluate(model, data_root: Path, datasets: List[str], n_per_dataset: int = 16, zooms=(1.0, 1.5, 2.0), tokens: int = 1800, device='cpu', max_area: int = 400_000,
             use_fp16: bool = False, exclude_groups=()) -> Dict:
    was_training = model.training
    model.eval()
    rows = []
    for rel in dev_frames(Path(data_root), datasets, n_per_dataset, exclude_groups=exclude_groups):
        s0 = _prep(load_instance(Path(data_root), rel), max_area)
        base_depth = None
        for k in zooms:
            s = s0 if k == 1.0 else DI.zoom(s0, k)
            try:
                pu, _ = _infer(model, s, tokens, device, None, use_fp16)
                fov = math.degrees(2 * math.atan(0.5 * s.hw[1] / s.K[0, 0]))
                pk, _ = _infer(model, s, tokens, device, fov, use_fp16)
            except Exception as e:                                           # prediction failures are reported, never dropped silently
                rows.append({'frame': rel, 'zoom': k, 'error': f'{type(e).__name__}: {e}'}); continue
            row = {'frame': rel, 'dataset': rel.split('/')[0], 'scene': s.scene, 'zoom': k, 'U': _metrics(pu, s), 'K': _metrics(pk, s)}
            if k == 1.0:
                base_depth = pu
            elif base_depth is not None:
                H, W = s0.hw
                w_, h_ = max(1, int(round(W / k))), max(1, int(round(H / k)))
                x0, y0 = int(round((W - w_) * .5)), int(round((H - h_) * .5))
                win = base_depth[y0:y0 + h_, x0:x0 + w_]
                import cv2
                dz = cv2.resize(pu, (win.shape[1], win.shape[0]), interpolation=cv2.INTER_NEAREST)
                mm = np.isfinite(dz) & np.isfinite(win) & (dz > 0) & (win > 0)
                row['zoom_delta_log'] = float(np.median(np.log(dz[mm] / win[mm]))) if mm.sum() > 50 else None
            rows.append(row)
    model.train(was_training)
    return {'rows': rows, 'summary': summarise(rows)}


def summarise(rows: List[Dict]) -> Dict:
    out = {'n_rows': len(rows), 'n_errors': sum('error' in r for r in rows), 'by_zoom': {}, 'by_dataset': {}}
    ok = [r for r in rows if 'error' not in r and r.get('U')]
    zooms = sorted({r['zoom'] for r in ok})
    for k in zooms:
        rr = [r for r in ok if r['zoom'] == k]
        # composite = geometric mean over datasets of the dataset means (protocol: EXPERIMENTAL_PROTOCOL.md section 4)
        for reg in ('U', 'K'):
            per = {}
            for r in rr:
                if r.get(reg):
                    per.setdefault(r['dataset'], []).append(r[reg]['abs_rel'])
            means = {d: float(np.mean(v)) for d, v in per.items()}
            out['by_zoom'].setdefault(str(k), {})[f'abs_rel_{reg}_composite'] = float(np.exp(np.mean(np.log(list(means.values()))))) if means else None
            out['by_zoom'][str(k)][f'abs_rel_{reg}_by_dataset'] = means
        dl = [abs(r['zoom_delta_log']) for r in rr if r.get('zoom_delta_log') is not None]
        out['by_zoom'][str(k)]['zoom_inconsistency_abs_delta_log_mean'] = float(np.mean(dl)) if dl else None
    comp = [v['abs_rel_U_composite'] for v in out['by_zoom'].values() if v.get('abs_rel_U_composite')]
    out['abs_rel_U_composite_mean_over_zooms'] = float(np.mean(comp)) if comp else None
    return out
