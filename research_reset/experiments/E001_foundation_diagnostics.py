"""E001 — MacBook diagnostics of MoGe-2 ViT-B / ViT-L on the 200-image exposed cohort (B0 baselines).

Measures (per image, regimes U = unknown intrinsics and K = known focal):
  * full metric suite at the V5 common protocol (short side 384, 1800 tokens) for reproduction against V5 D001;
  * the same at 1200 tokens (the token budget used by every research_reset screening arm);
  * scale-vs-shape decomposition (log_scale, y*, absrel_opt), depth-bin residuals, boundary metrics;
  * scale/geometry coupling quantities: predicted log metric scale, log median relative depth (z + t), shift, focal;
  * zoom consistency: the same physical pixels seen through a 1.5x central zoom (focal x1.5, depth unchanged);
  * latency (MPS, fp32, synchronised) and MPS driver memory.
Also writes the frozen-encoder feature cache (1200 tokens, original + horizontal flip) used by E010+.

Exposed diagnostic data only (AGENTS.md §10).  Oracle quantities (y*, absrel_opt) are diagnostics, never inputs.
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
from research_reset.models import moge_adapter as MA  # noqa: E402

OUT = ROOT / 'research_reset' / 'experiments' / 'E001_foundation_diagnostics'
SCRATCH = ROOT / 'DepthModelMax_Research' / '.scratch' / 'research_reset_20261218'
CACHE = SCRATCH / 'cache_t1200'


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()


def run_once(model, img, tokens, K_fed, device):
    enc = MA.encode(model, img, tokens)
    dec = MA.decode(model, enc)
    out = {'enc': enc, 'dec': dec, 'U': MA.recover_depth(dec['points'], dec['mask'], dec['log_scale'])}
    if K_fed is not None:
        fov = MA.fov_x_from_K(K_fed[[0, 1, 0, 1], [0, 1, 2, 2]], img.shape[-1])
        out['K'] = MA.recover_depth(dec['points'], dec['mask'], dec['log_scale'], fov_x=torch.tensor([fov], device=device))
    return out


def evaluate(rec, s: DI.DepthSample):
    gt = torch.from_numpy(s.depth); gv = torch.from_numpy(s.valid)
    pred, pv = to_gt_grid(rec['depth'][0].detach().cpu(), rec['valid'][0].detach().cpu(), s.hw)
    met = score(pred, pv, gt, gv)
    zr, zv = to_gt_grid(rec['z_rel'][0].detach().cpu(), rec['valid'][0].detach().cpu(), s.hw)
    m = gv & zv
    extra = {'shift': float(rec['shift'][0]), 'focal_rel': float(rec['focal'][0]),
             'log_med_zrel': float(torch.log(zr[m].median())) if int(m.sum()) > 10 else None}
    return met, extra, pred, pv


def main(argc: int, *argv: str) -> int:
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    names = [a for a in argv[1:] if a.startswith('moge2_')] or ['moge2_vitb', 'moge2_vitl']
    limit = int(next((a.split('=')[1] for a in argv[1:] if a.startswith('limit=')), 10 ** 9))
    OUT.mkdir(parents=True, exist_ok=True)
    (CACHE / 'gt').mkdir(parents=True, exist_ok=True)
    cohort = DI.V5Cohort()
    index = cohort.index()[:limit] if limit < 10 ** 9 else cohort.index()
    torch.manual_seed(0)
    for name in names:
        model, info = MA.load_moge2(name, device, verify=True)
        (CACHE / name).mkdir(parents=True, exist_ok=True)
        rec_path = OUT / f'records_{name}.jsonl'
        done = set()
        if rec_path.exists():
            done = {json.loads(l)['sample_id'] for l in rec_path.read_text().splitlines() if l.strip()}
        with open(OUT / f'model_{name}.json', 'w') as fh:
            json.dump({k: v for k, v in info.items()}, fh, indent=1, default=str)
        t0 = time.time()
        for n, (domain, idx, _) in enumerate(index):
            s = cohort.load(domain, idx)
            if s.sample_id in done:
                continue
            fed = DI.resize_short_side(s, 384)
            img = torch.from_numpy(fed.rgb).permute(2, 0, 1)[None].float().div(255).to(device)
            row = {'sample_id': s.sample_id, 'domain': domain, 'scene': s.scene, 'hw': list(s.hw), 'fed_hw': list(fed.hw),
                   'gt_pixels': int(s.valid.sum()), 'gt_median': float(np.median(s.depth[s.valid])),
                   'focal_gt_rel': float(fed.K[0, 0] / (0.5 * math.hypot(*fed.hw)))}
            with torch.no_grad():
                for tokens in (1800, 1200):
                    sync(device); ts = time.perf_counter()
                    o = run_once(model, img, tokens, fed.K, device)
                    sync(device); dt = time.perf_counter() - ts
                    if tokens == 1800:
                        o18 = o
                    row[f't{tokens}'] = {'forward_s': dt, 'mps_driver_bytes': int(torch.mps.driver_allocated_memory()) if device == 'mps' else None,
                                         'log_scale_pred': float(o['dec']['log_scale'][0]), 'grid': [o['enc']['base_h'], o['enc']['base_w']]}
                    for cam in ('U', 'K'):
                        if cam in o:
                            met, extra, pred_full, pv_full = evaluate(o[cam], s)
                            row[f't{tokens}'][cam] = {'metrics': met, **extra}
                    if tokens == 1200:
                        flip = DI.hflip(fed)
                        imgf = torch.from_numpy(flip.rgb).permute(2, 0, 1)[None].float().div(255).to(device)
                        ef = MA.encode(model, imgf, 1200)
                        np.savez(CACHE / name / f'{s.sample_id}.npz',
                                 feat=o['enc']['features'][0].cpu().half().numpy(), cls=o['enc']['cls'][0].cpu().numpy(),
                                 feat_flip=ef['features'][0].cpu().half().numpy(), cls_flip=ef['cls'][0].cpu().numpy(),
                                 grid=np.array([o['enc']['base_h'], o['enc']['base_w']]))
                        gpath = CACHE / 'gt' / f'{s.sample_id}.npz'
                        if not gpath.exists():
                            np.savez(gpath, depth=fed.depth, valid=fed.valid, K=fed.K, rgb_hw=np.array(fed.hw))
                # Zoom consistency (1800 tokens): physical pixels unchanged, focal x1.5.
                sz = DI.zoom(s, 1.5)
                fz = DI.resize_short_side(sz, 384)
                imgz = torch.from_numpy(fz.rgb).permute(2, 0, 1)[None].float().div(255).to(device)
                oz = run_once(model, imgz, 1800, fz.K, device)
                H, W = s.hw
                w, h = int(round(W / 1.5)), int(round(H / 1.5)); x0, y0 = int(round((W - w) * .5)), int(round((H - h) * .5))
                for cam in ('U', 'K'):
                    if cam not in oz:
                        continue
                    mz, ez, _, _ = evaluate(oz[cam], sz)
                    pf, pvf = to_gt_grid(o18[cam]['depth'][0].cpu(), o18[cam]['valid'][0].cpu(), s.hw)
                    win = (slice(y0, y0 + h), slice(x0, x0 + w))
                    gw = torch.from_numpy(s.depth[win]); vw = torch.from_numpy(s.valid[win]) & pvf[win]
                    if mz is not None and int(vw.sum()) > 10:
                        ls_full_win = float(torch.log(pf[win][vw].median()) - torch.log(gw[vw].median()))
                        row.setdefault('zoom1.5', {})[cam] = {'log_scale_zoom': mz['log_scale'], 'log_scale_full_window': ls_full_win,
                                                              'delta': mz['log_scale'] - ls_full_win, 'abs_rel_zoom': mz['abs_rel'],
                                                              'focal_rel_zoom': ez['focal_rel'], 'log_scale_pred_zoom': float(oz['dec']['log_scale'][0])}
            with open(rec_path, 'a') as fh:
                fh.write(json.dumps(row) + '\n')
            if n % 20 == 0:
                print(f'{name} {n + 1}/{len(index)} {time.time() - t0:.0f}s', flush=True)
        del model
        if device == 'mps':
            torch.mps.empty_cache()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
