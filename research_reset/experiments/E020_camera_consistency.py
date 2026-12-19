"""E020 — camera-consistency audit (preregistered in FINAL_RECOMMENDATION.md §20, session 1).

For each non-locked image (locked V6 scenes are dropped by the cohort index BEFORE any sample is loaded) and each
zoom factor k in {1.25, 1.5, 2}:
  full view  F : native image resized to short side 384 (K scaled)
  zoom view  Z_k: central native window of size (H/k, W/k) cropped (cx, cy shifted) and resized to short side 384
                  -> the image a camera with a k-times longer focal length records; planar depth unchanged
  blur view  B_k: F down-sampled by u_k = max(1, 384 k / short_side_native) and up-sampled back (same FoV and K):
                  reproduces the resolution loss of Z_k without any camera change (u_k = 1 -> Z_k needs no up-sampling)
Comparisons use exactly corresponding native pixels: both predictions are mapped (bilinear, historical support rule)
to the native grid of the window and compared on V = GT-valid AND both-prediction-valid pixels.
  Delta_med(k) = log median D_Z[V] - log median D_F[V]          (preregistered consistency measure; ideal 0)
  Delta_gm(k)  = mean log D_Z[V] - mean log D_F[V] = Delta_S + Delta_Z  (exact pathway split, log D = log S + log Z)
  e_F, e_Z     = log median D[V] - log median G[V]  (scale error of each view on the same pixels)
  Delta_blur(k)= mean log D_B - mean log D_F over the full image's valid pixels (interpolation/resolution effect only)
Regimes: U (model's own focal), K (true focal of each view supplied as fov_x).  All depths are planar z (metres).
Usage: E020_camera_consistency.py model=<moge2_vitb|moge2_vitl|foundationgeo> [limit=N]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.evaluation.metrics import score, to_gt_grid  # noqa: E402
from research_reset.models import foundation_adapters as FA  # noqa: E402
from research_reset.models import moge_adapter as MA  # noqa: E402

OUT = ROOT / 'research_reset' / 'experiments' / 'E020_camera_consistency'
ZOOMS = (1.25, 1.5, 2.0)
SHORT = 384


def tensor(s: DI.DepthSample, device):
    return torch.from_numpy(s.rgb).permute(2, 0, 1)[None].float().div(255).to(device)


def blur(img: torch.Tensor, u: float) -> torch.Tensor:
    h, w = img.shape[-2:]
    small = torch.nn.functional.interpolate(img, (max(1, round(h / u)), max(1, round(w / u))), mode='bilinear', align_corners=False, antialias=True)
    return torch.nn.functional.interpolate(small, (h, w), mode='bilinear', align_corners=False)


def fov(K: np.ndarray, w: int) -> float:
    return MA.fov_x_from_K([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], w)


def to_grid(p, shape):
    d, v = to_gt_grid(p['depth'].cpu(), p['valid'].cpu(), shape)
    S, _ = to_gt_grid(p['logS'].exp().cpu(), p['valid'].cpu(), shape)
    Z, _ = to_gt_grid(p['Z'].cpu(), p['valid'].cpu(), shape)
    return d, v, S, Z


def main(argc: int, *argv: str) -> int:
    opts = dict(a.split('=', 1) for a in argv[1:] if '=' in a)
    name = opts['model']
    limit = int(opts.get('limit', 10 ** 9))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = DI.V5Cohort(exclude_locked=True)           # locked scenes removed from the index before any load
    index = cohort.index()[:limit]
    assert not any(DI.v6_locked(d, sc) for d, _, sc in index)
    model = FA.load(name, device)
    rec_path = OUT / f'records_{name}.jsonl'
    done = {json.loads(l)['sample_id'] for l in rec_path.read_text().splitlines()} if rec_path.exists() else set()
    (OUT / f'model_{name}.json').write_text(json.dumps({'name': name, 'sha256': model.sha256, 'tokens': model.tokens,
                                                         'patch': model.patch, 'device': device, 'precision': 'fp32'}, indent=1))
    t0 = time.time()
    for n, (domain, idx, scene) in enumerate(index):
        sid = f'{domain}_{idx:03d}'
        if sid in done:
            continue
        s = cohort.load(domain, idx)
        H, W = s.hw
        F = DI.resize_short_side(s, SHORT)
        imgF = tensor(F, device)
        row = {'sample_id': sid, 'domain': domain, 'scene': scene, 'native_hw': [H, W]}
        pred = {}
        for cam in ('U', 'K'):
            pred[('F', cam)] = model.predict(imgF, None if cam == 'U' else fov(F.K, F.hw[1]), K=None if cam == 'U' else F.K)
        cams = [c for c in ('U', 'K') if pred[('F', c)] is not None]      # DA3-Metric: K only
        dF = {cam: to_grid(pred[('F', cam)], s.hw) for cam in cams}
        for cam in cams:
            m = score(dF[cam][0], dF[cam][1], torch.from_numpy(s.depth), torch.from_numpy(s.valid), boundaries=False)
            row[f'full_{cam}'] = {k: m[k] for k in ('abs_rel', 'absrel_opt', 'log_scale', 'n_scored')} if m else None
            row[f'full_{cam}_focal'] = pred[('F', cam)]['focal']
        for k in ZOOMS:
            w, h = int(round(W / k)), int(round(H / k))
            x0, y0 = int(round((W - w) / 2)), int(round((H - h) / 2))
            win = DI.crop(s, x0, y0, w, h)
            Zv = DI.resize_short_side(win, SHORT)
            u = max(1.0, SHORT / min(h, w))                  # up-sampling factor the zoom view needed
            imgZ = tensor(Zv, device)
            imgB = blur(imgF, u) if u > 1.0001 else None
            G = torch.from_numpy(win.depth); Gv = torch.from_numpy(win.valid)
            res = {'u_upsample': u}
            for cam in cams:
                pz = model.predict(imgZ, None if cam == 'U' else fov(Zv.K, Zv.hw[1]), K=None if cam == 'U' else Zv.K)
                dZ, vZ, SZ, ZZ = to_grid(pz, (h, w))
                dFw, vFw, SFw, ZFw = (t[y0:y0 + h, x0:x0 + w] for t in dF[cam])
                V = Gv & vZ & vFw & (G > 0)
                r = {'n_pix': int(V.sum()), 'focal_zoom': pz['focal'], 'focal_ratio_log': math.log(pz['focal'] / pred[('F', cam)]['focal'])}
                if int(V.sum()) >= 50:
                    lz, lf, lg = torch.log(dZ[V]), torch.log(dFw[V]), torch.log(G[V])
                    r['delta_med'] = float(lz.median() - lf.median())
                    r['delta_gm'] = float(lz.mean() - lf.mean())
                    r['delta_S'] = float(torch.log(SZ[V]).mean() - torch.log(SFw[V]).mean())
                    r['delta_Z'] = float(torch.log(ZZ[V]).mean() - torch.log(ZFw[V]).mean())
                    r['e_full_win'] = float(lf.median() - lg.median())
                    r['e_zoom'] = float(lz.median() - lg.median())
                    g = G[V]
                    r['absrel_full_win'] = float(((dFw[V] - g).abs() / g).mean())
                    r['absrel_zoom'] = float(((dZ[V] - g).abs() / g).mean())
                if imgB is not None:
                    pb = model.predict(imgB, None if cam == 'U' else fov(F.K, F.hw[1]), K=None if cam == 'U' else F.K)
                    dB, vB, _, _ = to_grid(pb, s.hw)
                    VB = torch.from_numpy(s.valid) & vB & dF[cam][1]
                    if int(VB.sum()) >= 50:
                        r['delta_blur_gm'] = float(torch.log(dB[VB]).mean() - torch.log(dF[cam][0][VB]).mean())
                        r['delta_blur_med'] = float(torch.log(dB[VB]).median() - torch.log(dF[cam][0][VB]).median())
                res[cam] = r
            row[f'z{k:g}'] = res
        with open(rec_path, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        if n % 25 == 0:
            print(f'{name} {n + 1}/{len(index)} {time.time() - t0:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
