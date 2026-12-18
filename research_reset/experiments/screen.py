"""Local frozen-encoder screening of candidate modules on MoGe-2 (research_reset E010-series).

Every arm shares: the frozen encoder (cached 1200-token features of the original, h-flipped and 1.25x/1.5x
central-zoom views), the trainable decoder (neck + points head + scale MLP; mask/normal heads frozen), the loss,
optimiser, schedule, step budget, seeds, folds and evaluation.  Arms differ only in the inserted module or in the
added label-free zoom-consistency objective.

Loss (identical across arms; MoGe-2-style decoupled supervision, simplified to its global terms):
  GT points  G_i = g_i K^-1 [u_i, v_i, 1]^T  at sampled GT-valid pixels i (fed-image grid)
  (a, t) = argmin sum_i w_i || a P_i + t e_z - G_i ||^2,  w_i = 1/g_i^2   (closed form, detached)
  L_shape  = mean_i || a P_i + t e_z - G_i ||_1 / g_i            (affine-invariant shape)
  L_scale  = (log s_hat - log a)^2                                (MoGe-2 metric-scale loss, target detached)
  L_metric = mean_i | log( s_hat exp(r_i) (z_i + t/a) ) - log g_i |   (r = regional field, 0 unless 'field')
  L = L_shape + L_scale + 0.5 L_metric      [+ 0.5 L_zc for the 'zc' arms]
  L_zc (label-free) = ( log median D(zoom view) - log median D(original, same window) )^2, with D = s_hat (z + t_solver)
                      using the model's own detached focal/shift solve (no GT).

This is a feasibility/screening harness on 200 exposed images; it cannot establish cross-domain generalisation.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.evaluation.metrics import score, to_gt_grid  # noqa: E402
from research_reset.models import moge_adapter as MA  # noqa: E402
from research_reset.models.modules import ModifiedMoGe, count_params  # noqa: E402

SCRATCH = ROOT / 'DepthModelMax_Research' / '.scratch' / 'research_reset_20261218'
CACHE = SCRATCH / 'cache_t1200'
ZOOMS = (1.25, 1.5)
DOMAINS = ['nyu', 'diode_indoor', 'eth3d', 'kitti', 'diode_outdoor']


# ------------------------------------------------------------------------------------------------ cache
def build_zoom_cache(model_name: str, device: str) -> None:
    model, _ = MA.load_moge2(model_name, device)
    cohort = DI.V5Cohort()
    for domain, idx, _ in cohort.index():
        sid = f'{domain}_{idx:03d}'
        path = CACHE / model_name / f'{sid}_zoom.npz'
        if path.exists():
            continue
        s = cohort.load(domain, idx)
        arrays = {}
        for z in ZOOMS:
            fz = DI.resize_short_side(DI.zoom(s, z), 384)
            img = torch.from_numpy(fz.rgb).permute(2, 0, 1)[None].float().div(255).to(device)
            with torch.no_grad():
                e = MA.encode(model, img, 1200)
            tag = f'z{z:g}'
            arrays[f'{tag}_feat'] = e['features'][0].cpu().half().numpy()
            arrays[f'{tag}_cls'] = e['cls'][0].cpu().numpy()
            arrays[f'{tag}_grid'] = np.array([e['base_h'], e['base_w']])
            arrays[f'{tag}_depth'] = fz.depth; arrays[f'{tag}_valid'] = fz.valid; arrays[f'{tag}_K'] = fz.K
        np.savez(path, **arrays)
    del model


class Views:
    """All cached views in CPU RAM.  view in {'orig', 'flip', 'z1.25', 'z1.5'}."""

    def __init__(self, model_name: str):
        self.data: Dict[str, Dict[str, Dict]] = {}
        cohort = DI.V5Cohort()
        self.samples = {}
        for domain, idx, _ in cohort.index():
            sid = f'{domain}_{idx:03d}'
            f = np.load(CACHE / model_name / f'{sid}.npz')
            g = np.load(CACHE / 'gt' / f'{sid}.npz')
            z = np.load(CACHE / model_name / f'{sid}_zoom.npz')
            hw = tuple(int(v) for v in g['rgb_hw'])
            K = g['K']
            Kf = K.copy(); Kf[0, 2] = (hw[1] - 1) - K[0, 2]
            v = {'orig': self._v(f['feat'], f['cls'], f['grid'], g['depth'], g['valid'], K, hw),
                 'flip': self._v(f['feat_flip'], f['cls_flip'], f['grid'], g['depth'][:, ::-1], g['valid'][:, ::-1], Kf, hw)}
            for zz in ZOOMS:
                t = f'z{zz:g}'
                v[t] = self._v(z[f'{t}_feat'], z[f'{t}_cls'], z[f'{t}_grid'], z[f'{t}_depth'], z[f'{t}_valid'], z[f'{t}_K'],
                               tuple(z[f'{t}_depth'].shape))
            self.data[sid] = v
            self.samples[sid] = (domain, idx)

    @staticmethod
    def _v(feat, cls, grid, depth, valid, K, hw):
        return {'feat': torch.from_numpy(np.ascontiguousarray(feat)), 'cls': torch.from_numpy(cls),
                'grid': (int(grid[0]), int(grid[1])), 'depth': torch.from_numpy(np.ascontiguousarray(depth)).float(),
                'valid': torch.from_numpy(np.ascontiguousarray(valid)), 'K': torch.from_numpy(K).float(), 'hw': hw}


def enc_of(v: Dict, device: str) -> Dict:
    return {'features': v['feat'][None].to(device).float(), 'cls': v['cls'][None].to(device).float(),
            'base_h': v['grid'][0], 'base_w': v['grid'][1], 'image_hw': v['hw']}


# ------------------------------------------------------------------------------------------------ model
def build(arm: str, model_name: str, device: str, seed: int, match_params: int = None):
    torch.manual_seed(seed)
    base, _ = MA.load_moge2(model_name, 'cpu')
    variant = {'B1': 'base', 'B1L': 'base', 'B2': 'local', 'C1': 'glx', 'C2': 'glx_noscale', 'C2b': 'glx_oneway', 'C3': 'field',
               'C4': 'base', 'C5': 'glx'}[arm]
    kw = {}
    if variant == 'local' and match_params:
        # choose the hidden width whose parameter count is closest to the GLX module's
        best = min(range(32, 513, 8), key=lambda h: abs(count_params(ModifiedMoGe(base, 'local', local_hidden=h).module) - match_params))
        kw['local_hidden'] = best
    m = ModifiedMoGe(base, variant, **kw).to(device)
    for p in m.base.parameters():
        p.requires_grad_(False)
    for part in (m.base.neck, m.base.points_head, m.base.scale_head):
        for p in part.parameters():
            p.requires_grad_(True)
    return m


def solve_alignment(P: torch.Tensor, G: torch.Tensor, g: torch.Tensor):
    w = 1.0 / g.square()
    a11 = (w * (P * P).sum(-1)).sum(); a12 = (w * P[:, 2]).sum(); a22 = w.sum()
    b1 = (w * (P * G).sum(-1)).sum(); b2 = (w * G[:, 2]).sum()
    det = a11 * a22 - a12 * a12
    a = (b1 * a22 - a12 * b2) / det
    t = (a11 * b2 - a12 * b1) / det
    return a.detach(), t.detach()


def view_loss(m: ModifiedMoGe, v: Dict, device: str, gen: torch.Generator, n_pix: int = 3000):
    dec = m.forward_features(enc_of(v, device))
    valid = v['valid']
    idx = torch.nonzero(valid.flatten()).squeeze(1)
    if idx.numel() < 50:
        return None
    pick = idx[torch.randperm(idx.numel(), generator=gen)[:n_pix]]
    h, w = v['hw']
    rows, cols = (pick // w).to(device), (pick % w).to(device)
    g = v['depth'].flatten()[pick].to(device)
    K = v['K'].to(device)
    G = torch.stack([(cols.float() - K[0, 2]) / K[0, 0] * g, (rows.float() - K[1, 2]) / K[1, 1] * g, g], dim=-1)
    P = dec['points'][0, rows, cols]                                    # (n, 3)
    a, t = solve_alignment(P.detach(), G, g)
    if not (torch.isfinite(a) and a > 0):
        return None
    l_shape = ((a * P + torch.stack([torch.zeros_like(t), torch.zeros_like(t), t]) - G).abs().sum(-1) / g).mean()
    l_scale = (dec['log_scale'][0] - torch.log(a)).square()
    zr = (P[:, 2] + (t / a)).clamp_min(1e-4)
    r = dec['log_field'][0, rows, cols] if 'log_field' in dec else 0.0
    l_metric = (dec['log_scale'][0] + r + torch.log(zr) - torch.log(g)).abs().mean()
    return l_shape + l_scale + 0.5 * l_metric, dec


def zoom_consistency(m: ModifiedMoGe, vo: Dict, vz: Dict, zf: float, device: str):
    """Label-free: predicted metric median depth of the central window must not change under a 1/zf crop-zoom."""
    do = m.forward_features(enc_of(vo, device)); dz = m.forward_features(enc_of(vz, device))
    with torch.no_grad():
        so = MA.recover_depth(do['points'].detach(), do['mask'], do['log_scale'].detach())['shift']
        sz = MA.recover_depth(dz['points'].detach(), dz['mask'], dz['log_scale'].detach())['shift']
    h, w = vo['hw']
    ww, hh = int(round(w / zf)), int(round(h / zf)); x0, y0 = int(round((w - ww) / 2)), int(round((h - hh) / 2))
    zo = (do['points'][0, y0:y0 + hh, x0:x0 + ww, 2] + so[0]).clamp_min(1e-4)
    zz = (dz['points'][0, ..., 2] + sz[0]).clamp_min(1e-4)
    lo = do['log_scale'][0] + torch.log(zo).median()
    lz = dz['log_scale'][0] + torch.log(zz).median()
    return (lo - lz).square()


def train(arm: str, model_name: str, train_ids: List[str], views: Views, device: str, seed: int, steps: int, accum: int,
          lr_pre: float, lr_new: float, match_params: int = None, log=None):
    m = build(arm, model_name, device, seed, match_params)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    pre = [p for part in (m.base.neck, m.base.points_head, m.base.scale_head) for p in part.parameters()]
    new = m.new_parameters()
    groups = [{'params': pre, 'lr': lr_pre}] + ([{'params': new, 'lr': lr_new}] if new else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    use_zc = arm in ('C4', 'C5')
    m.train()
    curve = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(accum):
            sid = train_ids[rng.integers(len(train_ids))]
            vname = ['orig', 'flip', 'z1.25', 'z1.5'][rng.integers(4)]
            out = view_loss(m, views.data[sid][vname], device, gen)
            if out is None:
                continue
            loss = out[0]
            if use_zc:
                loss = loss + 0.5 * zoom_consistency(m, views.data[sid]['orig'], views.data[sid]['z1.5'], 1.5, device)
            (loss / accum).backward()
            tot += float(loss) / accum
        torch.nn.utils.clip_grad_norm_([p for g_ in groups for p in g_['params']], 1.0)
        opt.step(); sched.step()
        curve.append(tot)
    m.eval()
    return m, curve


@torch.no_grad()
def evaluate(m: ModifiedMoGe, ids: List[str], views: Views, natives: Dict, device: str) -> Dict[str, Dict]:
    out = {}
    for sid in ids:
        s = natives[sid]
        vo = views.data[sid]['orig']
        dec = m.forward_features(enc_of(vo, device))
        field = dec.get('log_field')
        row = {}
        fov = MA.fov_x_from_K(vo['K'][[0, 1, 0, 1], [0, 1, 2, 2]].numpy(), vo['hw'][1])
        for cam, fx in (('U', None), ('K', torch.tensor([fov], device=device))):
            rec = MA.recover_depth(dec['points'], dec['mask'], dec['log_scale'], fov_x=fx)
            depth = rec['depth'] * (field.exp() if field is not None else 1.0)
            pred, pv = to_gt_grid(depth[0].cpu(), rec['valid'][0].cpu(), s.hw)
            met = score(pred, pv, torch.from_numpy(s.depth), torch.from_numpy(s.valid), boundaries=(cam == 'U'))
            row[cam] = met
            if cam == 'U':
                row['log_scale_pred'] = float(dec['log_scale'][0])
        # zoom-consistency on the held-out image (label-free quantity; GT used only to fix the identical pixel set)
        vz = views.data[sid]['z1.5']
        dz = m.forward_features(enc_of(vz, device))
        rz = MA.recover_depth(dz['points'], dz['mask'], dz['log_scale'])
        ro = MA.recover_depth(dec['points'], dec['mask'], dec['log_scale'])
        h, w = vo['hw']; ww, hh = int(round(w / 1.5)), int(round(h / 1.5)); x0, y0 = int(round((w - ww) / 2)), int(round((h - hh) / 2))
        dzm = rz['depth'][0] * (dz['log_field'][0].exp() if 'log_field' in dz else 1.0)
        dom = ro['depth'][0] * (field[0].exp() if field is not None else 1.0)
        a = dom[y0:y0 + hh, x0:x0 + ww]; va = ro['valid'][0, y0:y0 + hh, x0:x0 + ww]
        if va.sum() > 10 and rz['valid'][0].sum() > 10:
            row['zoom_delta'] = float(torch.log(dzm[rz['valid'][0]].median()) - torch.log(a[va].median()))
        out[sid] = row
    return out


def summarise(per_image: Dict[str, Dict], views: Views) -> Dict:
    res = {}
    for cam in ('U', 'K'):
        per = {}
        for d in DOMAINS:
            v = [r[cam] for sid, r in per_image.items() if views.samples[sid][0] == d and r.get(cam)]
            if v:
                per[d] = {k: float(np.mean([x[k] for x in v if k in x])) for k in ('abs_rel', 'absrel_opt', 'aligned_abs_rel', 'd1', 'rmse', 'edge_abs_rel')}
                per[d]['n'] = len(v)
        res[cam] = per
    zd = [r['zoom_delta'] for r in per_image.values() if 'zoom_delta' in r]
    res['zoom_abs_delta'] = float(np.mean(np.abs(zd))) if zd else None
    return res


def main(argc: int, *argv: str) -> int:
    opts = dict(a.split('=', 1) for a in argv[1:] if '=' in a)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model_name = opts.get('model', 'moge2_vitb')
    if opts.get('cache') == '1':
        build_zoom_cache(model_name, device)
        return 0
    exp = opts.get('exp', 'E010')
    out_dir = ROOT / 'research_reset' / 'experiments' / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = opts.get('arms', 'B0,B1,B2,C1,C2,C3,C4').split(',')
    seeds = [int(s) for s in opts.get('seeds', '0').split(',')]
    scheme = opts.get('scheme', 'scene5')            # scene5 | lodo
    folds_sel = [int(f) for f in opts['folds'].split(',')] if 'folds' in opts else None
    steps, accum = int(opts.get('steps', 150)), int(opts.get('accum', 4))
    lr_pre, lr_new = float(opts.get('lr_pre', 1e-5)), float(opts.get('lr_new', 1e-4))
    views = Views(model_name)
    cohort = DI.V5Cohort()
    natives = {sid: cohort.load(*views.samples[sid]) for sid in views.data}
    ids = sorted(views.data)
    if scheme == 'scene5':
        fold = DI.group_kfold([natives[s].scene for s in ids], 5, 'research_reset_scene5', strata=[views.samples[s][0] for s in ids])
    elif scheme == 'lodo':
        fold = [DOMAINS.index(views.samples[s][0]) for s in ids]
    else:
        raise ValueError(scheme)
    nf = max(fold) + 1
    # parameter budget of the GLX module for the parameter-matched control
    tmp = build('C1', model_name, 'cpu', 0)
    glx_params = count_params(tmp.module)
    del tmp
    rec_path = out_dir / f'per_image_{scheme}.jsonl'
    done = set()
    if rec_path.exists():
        for l in rec_path.read_text().splitlines():
            r = json.loads(l); done.add((r['arm'], r['seed'], r['fold']))
    meta = {'model': model_name, 'scheme': scheme, 'steps': steps, 'accum': accum, 'lr_pre': lr_pre, 'lr_new': lr_new,
            'glx_params': glx_params, 'device': device, 'folds': nf, 'fold_of': dict(zip(ids, fold))}
    (out_dir / f'meta_{scheme}.json').write_text(json.dumps(meta, indent=1))
    for arm in arms:
        for seed in (seeds if arm != 'B0' else [0]):
            for f in range(nf):
                if folds_sel is not None and f not in folds_sel:
                    continue
                if (arm, seed, f) in done:
                    continue
                test = [s for s, k in zip(ids, fold) if k == f]
                train_ids = [s for s, k in zip(ids, fold) if k != f]
                t0 = time.time()
                if arm == 'B0':
                    m = build('B1', model_name, device, seed); m.eval(); curve = []
                else:
                    # B1L = B1 with twice the optimiser steps: the equal-compute control for the zoom-consistency
                    # arms, which run two extra forward passes per view-pass.
                    n_steps = 2 * steps if arm == 'B1L' else steps
                    m, curve = train(arm, model_name, train_ids, views, device, seed, n_steps, accum, lr_pre, lr_new, glx_params)
                t_train = time.time() - t0
                per = evaluate(m, test, views, natives, device)
                n_new = count_params(m.module) if m.module is not None else (count_params(m.field) if m.field is not None else 0)
                with open(rec_path, 'a') as fh:
                    fh.write(json.dumps({'arm': arm, 'seed': seed, 'fold': f, 'train_s': t_train, 'eval_s': time.time() - t0 - t_train,
                                         'new_params': n_new, 'curve': curve, 'per_image': per}) + '\n')
                print(f'{exp} {scheme} {arm} seed{seed} fold{f} new={n_new} train {t_train:.0f}s', flush=True)
                del m
                if device == 'mps':
                    torch.mps.empty_cache()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
