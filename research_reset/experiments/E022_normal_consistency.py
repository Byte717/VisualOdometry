"""E022 — do MoGe-2's normal-head predictions contain geometry that its point map does not express?
(preregistered in RESEARCH_JOURNAL.md, session 2).  Frozen MoGe-2 ViT-L, dense-GT domains, regime U, 1,800 tokens.

Per image (native GT grid, K = dataset intrinsics, every normal oriented toward the camera):
  err_head   : angle between the normal head's prediction (bilinearly resized, renormalised) and GT normals
  err_points : angle between normals of the predicted metric depth map (same finite-difference operator as GT) and GT
  after a TRAINING-FREE NormalRefine pass (gate 1, 3 iterations, fixed image-edge-aware weights exp(-|dI|/0.1)):
  err_refined, and raw / oracle-scalar AbsRel before and after (shape must not degrade)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.evaluation.metrics import score, to_gt_grid  # noqa: E402
from research_reset.experiments.E021_layer_probe import gt_normals  # noqa: E402
from research_reset.models import moge_adapter as MA  # noqa: E402
from research_reset.models.modules import NormalRefine  # noqa: E402

OUT = ROOT / 'research_reset' / 'experiments' / 'E022_normal_consistency'
DENSE = ('nyu', 'diode_indoor', 'diode_outdoor', 'eth3d')


def angle(a, b, ok):
    d = np.clip((a[ok] * b[ok]).sum(-1), -1, 1)
    return float(np.degrees(np.arccos(d)).mean())


def edge_logits(image: torch.Tensor, sigma: float = 0.1) -> torch.Tensor:
    nb = NormalRefine.neighbours(image)                       # (B,3,8,H,W)
    return -(nb - image[:, :, None]).abs().sum(1) / sigma     # (B,8,H,W)


def main(argc: int, *argv: str) -> int:
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    OUT.mkdir(parents=True, exist_ok=True)
    model, info = MA.load_moge2('moge2_vitl', device, verify=True)
    ref = NormalRefine(feat_ch=1, iterations=3).to(device)
    cohort = DI.V5Cohort(exclude_locked=True)
    rows = []
    for domain, idx, scene in cohort.index():
        if domain not in DENSE:
            continue
        s = cohort.load(domain, idx)
        f = DI.resize_short_side(s, 384)
        img = torch.from_numpy(f.rgb).permute(2, 0, 1)[None].float().div(255).to(device)
        with torch.no_grad():
            enc = MA.encode(model, img, 1800)
            dec = MA.decode(model, enc)
            r0 = MA.recover_depth(dec['points'], dec['mask'], dec['log_scale'])
            P1 = ref(dec['points'].float(), dec['normal'].float(), dec['mask'], torch.zeros(1, 1, *f.hw, device=device), img,
                     r0['focal'], r0['shift'], gate_override=1.0, weight_fn=edge_logits)
            z1 = (P1[..., 2] + r0['shift'][:, None, None]) * dec['log_scale'].exp()[:, None, None]
        K = s.K.astype(np.float64)
        Ngt, Vgt = gt_normals(s.depth.astype(np.float64), s.valid, K)
        out = {'sample_id': f'{domain}_{idx:03d}', 'domain': domain, 'scene': scene}
        nh = torch.nn.functional.interpolate(dec['normal'].permute(0, 3, 1, 2).float(), s.hw, mode='bilinear', align_corners=False)
        nh = torch.nn.functional.normalize(nh, dim=1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
        # MoGe normal convention -> camera frame of the GT operator: check orientation empirically per image and orient to camera
        u, v = np.meshgrid(np.arange(s.hw[1]), np.arange(s.hw[0]))
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=np.float64)], -1)
        nh = np.where((nh * rays).sum(-1, keepdims=True) > 0, -nh, nh)
        for tag, depth_t, valid_t in (('points', r0['depth'][0], r0['valid'][0]), ('refined', z1[0], r0['valid'][0])):
            d, vmask = to_gt_grid(depth_t.cpu(), valid_t.cpu(), s.hw)
            Np, Vp = gt_normals(d.numpy().astype(np.float64), vmask.numpy() & (d.numpy() > 0), K)
            ok = Vgt & Vp
            out[f'err_{tag}'] = angle(Np, Ngt, ok)
            m = score(d, vmask, torch.from_numpy(s.depth), torch.from_numpy(s.valid), boundaries=False)
            out[f'absrel_{tag}'] = m['abs_rel']; out[f'shape_{tag}'] = m['absrel_opt']
            if tag == 'points':
                out['err_head'] = angle(nh, Ngt, ok)
                out['n_normal_px'] = int(ok.sum())
        rows.append(out)
    res = {'n_images': len(rows), 'model_sha256': info['sha256']}
    for key in ('err_head', 'err_points', 'err_refined', 'absrel_points', 'absrel_refined', 'shape_points', 'shape_refined'):
        res[key] = float(np.mean([r[key] for r in rows]))
        res[key + '_per_domain'] = {d: float(np.mean([r[key] for r in rows if r['domain'] == d])) for d in DENSE}
    res['rule'] = {'head_better_by_deg': res['err_points'] - res['err_head'], 'refine_gain_deg': res['err_points'] - res['err_refined'],
                   'shape_change_rel': res['shape_refined'] / res['shape_points'] - 1}
    res['rule']['supported'] = bool(res['rule']['head_better_by_deg'] >= 3 and res['rule']['refine_gain_deg'] >= 1 and res['rule']['shape_change_rel'] <= 0.01)
    (OUT / 'per_image.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    (OUT / 'results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith('per_domain')}, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
