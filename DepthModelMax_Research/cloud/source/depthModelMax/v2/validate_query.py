"""Pre-production checks for the learned query-conditioned V2 decoder (run on the GPU workstation).

  python -m depthModelMax.v2.validate_query --out ~/vo_max/runs/validate_query \\
      --init-from ~/vo_max/runs/teacher_v2/checkpoints/best_infer.pt

Writes ``report.json`` / ``report.md`` and PNGs into ``--out`` (results are
saved after every check, so a crash keeps what finished). Exit code 1 if any
check fails. Needs CUDA unless ``--allow-cpu --device cpu``.

Checks (numbers match the request this file was written for):

 1  responses depend on the query distance (dS/dlog q, spread across queries, permuted-label test)
 2  gradients reach the distance encoder and query-conditioned decoder (similarity loss)
 3  gradients from the final metric depth reach them through the curve fit (depth loss only)
 4  reconstruction of ideal ratio curves (soft and hard fit, several query counts)
 5  numerical stability over 0.05-300 m, noisy/degenerate responses, bf16 inputs, all sigmas
 6  overfitting a tiny set of real NYU + DIODE training crops: similarity-map AND recovered-depth error drop
 7  plots of learned S(q) curves for pixels at different depths, and similarity maps
 8  refined vs pre-refiner depth near GT depth boundaries
 9  GPU memory, train-step throughput, inference latency split into shared vs per-query, FLOPs
10  initialization from an older checkpoint (read-only) and save/reload equality

Direct-depth shortcut diagnostics (reported, not pass/fail): accuracy vs number
of queries, the curve residual (do responses carry more than one scalar per
pixel?), and its correlation with depth error. A response that is exactly an
ideal ratio curve everywhere is equivalent to a scalar depth; that is a
measurement, not a failure, and the report says which case was observed.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import sys
import tempfile
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from .data.dataset import TrainDataset, ValDataset, build_splits
from .losses import ABLATIONS, LossConfig, compute_losses, make_targets
from .metrics import boundary_metrics, depth_metrics, mean_of
from .model import (CurveFit, DepthModelV2, ModelConfig, count_parameters, init_from_checkpoint, load_inference,
                    normalize, prepare_input, restore_map, sample_maps)

LOG_MIN, LOG_MAX = math.log(0.05), math.log(300.0)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

class Report:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.data: dict = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'checks': {}}

    def add(self, key: str, ok: bool | None, **values) -> None:
        self.data['checks'][key] = {'pass': ok, **values}
        status = 'PASS' if ok else ('INFO' if ok is None else 'FAIL')
        brief = {k: v for k, v in values.items() if isinstance(v, (int, float, str, bool)) and k != 'note'}
        print(f'[{status}] {key}: {json.dumps(brief, default=float)[:600]}', flush=True)
        self.save()

    def save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / 'report.json').write_text(json.dumps(self.data, indent=2, default=float))
        lines = ['# DepthModelMax V2 query-decoder validation', '', f'started {self.data["started"]}', '']
        for k, v in self.data['checks'].items():
            status = 'PASS' if v['pass'] else ('INFO' if v['pass'] is None else 'FAIL')
            lines.append(f'## {k}: {status}')
            for kk, vv in v.items():
                if kk != 'pass':
                    lines.append(f'- **{kk}**: `{json.dumps(vv, default=float)[:2000]}`')
            lines.append('')
        (self.out / 'report.md').write_text('\n'.join(lines))

    @property
    def failed(self) -> list[str]:
        return [k for k, v in self.data['checks'].items() if v['pass'] is False]


def sync(device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def amp_ctx(device):
    enabled = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    return torch.autocast(device.type, torch.bfloat16, enabled=enabled)


# ----------------------------------------------------------------------------
# Plots (cv2 only; matplotlib is not part of the environment)
# ----------------------------------------------------------------------------

COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75)]


def plot_curves(series, title: str, size=(360, 520), xr=(0.05, 300.0), yr=(0.0, 1.05)) -> np.ndarray:
    """series: list of (x values, y values, BGR colour, label, dashed). Log x axis."""
    H, W = size
    img = np.full((H, W, 3), 255, np.uint8)
    left, right, top, bottom = 48, 12, 26, 40
    lx0, lx1 = math.log(xr[0]), math.log(xr[1])
    px = lambda q: int(left + (math.log(max(q, 1e-9)) - lx0) / (lx1 - lx0) * (W - left - right))
    py = lambda s: int(H - bottom - (min(max(s, yr[0]), yr[1]) - yr[0]) / (yr[1] - yr[0]) * (H - top - bottom))
    cv2.rectangle(img, (left, top), (W - right, H - bottom), (0, 0, 0), 1)
    for d in (0.1, 1, 10, 100):
        if xr[0] <= d <= xr[1]:
            cv2.line(img, (px(d), H - bottom), (px(d), top), (225, 225, 225), 1)
            cv2.putText(img, f'{d:g}m', (px(d) - 14, H - bottom + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    for s in (0.0, 0.5, 1.0):
        cv2.putText(img, f'{s:.1f}', (8, py(s) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(img, title, (left, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    for k, (xs, ys, color, label, dashed) in enumerate(series):
        pts = np.array([[px(float(a)), py(float(b))] for a, b in zip(xs, ys)], np.int32)
        if dashed:
            for i in range(0, len(pts) - 1, 2):
                cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), color, 1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
        cv2.putText(img, label, (left + 6, top + 14 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
    return img


def grid_image(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    return np.concatenate(rows, 0)


def gray(m: np.ndarray, label: str) -> np.ndarray:
    img = cv2.cvtColor((np.clip(m, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return img


# ----------------------------------------------------------------------------
# Data and models
# ----------------------------------------------------------------------------

def load_tiny_set(data_root: Path, per_dataset: int, crop, seed: int):
    """Deterministic centre crops of training rows: NYU, and DIODE split evenly between indoor and outdoor."""
    train, val, info = build_splits(data_root, ['nyu', 'diode'], seed=seed)
    if not train:
        raise SystemExit(f'no NYU/DIODE training caches under {data_root}')
    items = []
    for split in train:
        ds = TrainDataset([split], crop, augment=False)
        groups = ds.groups[0]
        per_group = max(1, per_dataset // max(1, len(groups)))
        for g in groups:
            for pos in g[np.linspace(0, len(g) - 1, min(per_group, len(g))).astype(int)]:
                item = ds[int(pos)]
                item['name'] = f'{split.name}/{split.domain_of(int(split.indices[int(pos)]))}/{int(split.indices[int(pos)])}'
                items.append(item)
    names = [it.pop('name') for it in items]
    return default_collate(items), names, val, info


def to_inputs(batch, device):
    x = normalize(batch['rgb'].to(device).float() / 255)
    return x, batch['depth'].to(device), batch['mask'].to(device), batch['dmin'].to(device), batch['dmax'].to(device)


def build(args, head: str, device, **over) -> DepthModelV2:
    kw = dict(backbone=args.backbone, head=head, pretrained=not args.no_pretrained,
              backbone_overrides={'depth': args.backbone_depth} if args.backbone_depth else {})
    kw.update(over)
    return DepthModelV2(ModelConfig(**kw)).to(device)


def ablation_for(head: str) -> str:
    return {'query': 'query', 'mixture': 'mixture', 'direct': 'direct_ratio', 'bins': 'bins_ratio'}[head]


def group_grad_norms(model) -> dict[str, float]:
    prefixes = ['query.distance.', 'query.context.', 'query.film0.', 'query.blocks.', 'query.coef.', 'query.out.',
                'query.inp.', 'query.lowrank.', 'mixture.', 'head_trunk.', 'fusion.', 'refiner.', 'head_out.']
    out = {}
    for p in prefixes:
        sq = [float(param.grad.float().square().sum()) for n, param in model.named_parameters()
              if n.startswith(p) and param.grad is not None]
        if any(n.startswith(p) for n, _ in model.named_parameters()):
            out[p.rstrip('.')] = math.sqrt(sum(sq)) if sq else 0.0
    return out


@torch.no_grad()
def evaluate_set(model, x, depth, mask, queries: int | None = None, decode='soft', chunk=4) -> dict:
    """Ratio-map MSE at the inference queries, curve-fit depth AbsRel, refined AbsRel on (N,...) tensors."""
    model.eval()
    fit_rows, ref_rows, hard_rows = [], [], []
    sq, cnt = 0.0, 0
    for s in range(0, x.shape[0], chunk):
        xs, gt, m = x[s:s + chunk], depth[s:s + chunk], mask[s:s + chunk]
        q = model.default_queries(xs.shape[0], queries, xs.device) if model.is_query_head else None
        with amp_ctx(x.device):
            out = model(xs, queries=q) if model.is_query_head else model(xs)
        ref_rows += depth_metrics(out['depth'][:, 0].float(), gt[:, 0], m[:, 0])
        fit_rows += depth_metrics(out['coarse_log_depth'][:, 0].float().exp(), gt[:, 0], m[:, 0])
        if model.is_query_head:
            hard = model.recover(out['S'], q, hard=True)['log_depth'].clamp(model.log_min, model.log_max)
            hard = F.interpolate(hard, gt.shape[-2:], mode='bilinear', align_corners=False)
            hard_rows += depth_metrics(hard[:, 0].exp(), gt[:, 0], m[:, 0])
            S = F.interpolate(out['S'], gt.shape[-2:], mode='bilinear', align_corners=False)
            lq = q.float().log()
        else:
            lq = model.default_queries(xs.shape[0], queries or 32, xs.device).float().log()
            S = model.ratio_response(out, lq.exp())
        target = torch.exp(-(lq[:, :, None, None] - gt.clamp_min(1e-6).log()).abs())
        mm = (m & (gt > 0)).float()
        sq += float(((S - target).square() * mm).sum())
        cnt += int(mm.sum()) * S.shape[1]
    model.train()
    res = {'ratio_mse': sq / max(1, cnt), 'fit_abs_rel': mean_of(fit_rows).get('abs_rel'),
           'refined_abs_rel': mean_of(ref_rows).get('abs_rel'), 'refined_d1': mean_of(ref_rows).get('d1')}
    if hard_rows:
        res['hard_abs_rel'] = mean_of(hard_rows).get('abs_rel')
    return res


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

def check_ideal_reconstruction(rep: Report) -> None:
    fit = CurveFit(LOG_MIN, LOG_MAX, 256, 0.5)
    lz = torch.linspace(LOG_MIN, LOG_MAX, 2000)
    mid = (lz > math.log(0.1)) & (lz < math.log(150))
    rows = {}
    ok = True
    for Q in (4, 8, 16, 32, 64):
        lq = torch.linspace(LOG_MIN, LOG_MAX, Q)[None]
        S = torch.exp(-(lq[:, :, None] - lz[None, None]).abs())
        for hard in (False, True):
            u = fit(S, lq, 0.1, 0.6, hard=hard)['u'][0].clamp(LOG_MIN, LOG_MAX)
            err = (u - lz).abs()
            rel = (err.exp() - 1)
            rows[f'Q{Q}_{"hard" if hard else "soft"}'] = {
                'max_rel_err_all': float(rel.max()), 'max_rel_err_0.1-150m': float(rel[mid].max()),
                'mean_rel_err': float(rel.mean())}
            if Q >= 16:
                ok &= float(rel[mid].max()) < 0.02
    # robustness to noise (soft fit averages, hard fit does not)
    lq = torch.linspace(LOG_MIN, LOG_MAX, 32)[None]
    g = torch.Generator().manual_seed(0)
    S = (torch.exp(-(lq[:, :, None] - lz[None, None]).abs()) + 0.03 * torch.randn(1, 32, 2000, generator=g)).clamp(0, 1)
    noisy = {}
    for hard in (False, True):
        u = fit(S, lq, 0.1, 0.6, hard=hard)['u'][0].clamp(LOG_MIN, LOG_MAX)
        noisy['hard' if hard else 'soft'] = float(((u - lz).abs().exp() - 1)[mid].mean())
    rep.add('4_ideal_curve_reconstruction', ok, by_query_count=rows, noise_std003_mean_rel_err=noisy,
            criterion='max relative error < 2% for 0.1-150 m with >= 16 log-spaced queries (soft and hard)')


def check_numerics(rep: Report, device) -> None:
    fit = CurveFit(LOG_MIN, LOG_MAX, 256, 0.5).to(device)
    lq = torch.linspace(LOG_MIN, LOG_MAX, 32, device=device)[None]
    lz = torch.linspace(LOG_MIN - 1, LOG_MAX + 1, 512, device=device)
    ideal = torch.exp(-(lq[:, :, None] - lz[None, None]).abs())
    cases = {'ideal_beyond_range': ideal, 'zeros': torch.zeros_like(ideal), 'ones': torch.ones_like(ideal),
             'uniform_random': torch.rand_like(ideal), 'noisy': (ideal + 0.1 * torch.randn_like(ideal)).clamp(0, 1),
             'bf16_rounded': ideal.bfloat16().float(), 'tiny_1e-8': torch.full_like(ideal, 1e-8)}
    bad = []
    for name, S in cases.items():
        for sigma in (0.0, 0.05, 0.1, 0.3, 1.0):
            for hard in (False, True):
                S_ = S.clone().requires_grad_(True)
                with amp_ctx(device):  # the fit must disable autocast itself
                    res = fit(S_, lq, sigma, 0.6, hard=hard)
                (gS,) = torch.autograd.grad(res['u'].sum() + res['err'].sum(), S_, allow_unused=True)
                finite = all(torch.isfinite(v).all() for v in res.values()) and (gS is None or torch.isfinite(gS).all())
                if not finite:
                    bad.append(f'{name}/sigma{sigma}/{"hard" if hard else "soft"}')
    rep.add('5_numerical_stability', not bad, failing_cases=bad, cases=list(cases),
            note='values and gradients finite for every case, sigma and fit type, inside bf16 autocast')


def check_init_and_reload(rep: Report, args, device) -> None:
    res = {}
    ok = True
    if args.init_from:
        path = Path(args.init_from).expanduser()
        stat0 = path.stat()
        head = hashlib.sha256(path.open('rb').read(1 << 20)).hexdigest()
        model = build(args, 'query', device)
        report = init_from_checkpoint(model, path)
        stat1 = path.stat()
        unchanged = (stat0.st_size, stat0.st_mtime_ns) == (stat1.st_size, stat1.st_mtime_ns) and \
            head == hashlib.sha256(path.open('rb').read(1 << 20)).hexdigest()
        res['init'] = {k: report[k] for k in ('source', 'source_format', 'source_step', 'source_head', 'reused',
                                             'extended', 'shape_mismatch', 'new', 'unused_in_checkpoint')}
        res['source_checkpoint_unchanged'] = unchanged
        ok &= unchanged and not report['shape_mismatch'] and 'backbone' in report['reused']
        (rep.out / 'init_report.json').write_text(json.dumps(report, indent=2, default=str))
        del model
    else:
        res['init'] = 'skipped (no --init-from)'
    # save / reload equality for every head
    from .train import FULL_FORMAT, INFER_FORMAT, atomic_save, load_full
    x = torch.rand(1, 3, 300, 410, device=device)
    for head in ('query', 'mixture', 'direct'):
        model = build(args, head, device)
        with torch.no_grad():  # move away from zero init so equality is meaningful
            for p in model.parameters():
                if not p.abs().sum():
                    p.add_(0.02 * torch.randn_like(p))
        opt = torch.optim.AdamW(model.new_parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory(dir=rep.out) as d:
            atomic_save({'format': INFER_FORMAT, 'state_dict': model.state_dict(), 'step': 0, 'val': None,
                         'model_config': {**model.config.to_dict(), 'pretrained': False}}, Path(d) / 'infer.pt')
            atomic_save({'format': FULL_FORMAT, 'model': model.state_dict(), 'optimizer': opt.state_dict(), 'step': 0,
                         'model_config': model.config.to_dict()}, Path(d) / 'full.pt')
            loaded = load_inference(Path(d) / 'infer.pt', device)
            full = load_full(Path(d) / 'full.pt')
            again = DepthModelV2(dataclasses.replace(model.config, pretrained=False)).to(device)
            again.load_state_dict(full['model'])
        model.eval()
        again.eval()
        diffs = {}
        for decode in (('refined', 'soft', 'hard') if model.is_query_head else ('refined',)):
            a = model.predict(x, decode=decode)
            diffs[decode] = max(float((a - loaded.predict(x, decode=decode)).abs().max()),
                                float((a - again.predict(x, decode=decode)).abs().max()))
        res[f'reload_{head}_max_abs_diff_m'] = diffs
        ok &= all(v < 1e-3 for v in diffs.values())
        del model, loaded, again
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    rep.add('10_checkpoint_init_and_reload', ok, **res)


def check_gradients(rep: Report, model, lcfg_base: LossConfig, x, depth, mask, dmin, dmax, tag: str) -> None:
    """2: similarity loss alone, 3: final-depth loss alone; each must reach the query modules."""
    results = {}
    ok = True
    for key, cfg in (('2_ratio_loss_only', dataclasses.replace(lcfg_base, l1log=0, silog=0, grad=0, coarse=0, ratio=1.0,
                                                             consistency=0, aux=0)),
                     ('3_final_depth_loss_only', dataclasses.replace(lcfg_base, l1log=1.0, silog=0, grad=0, coarse=0,
                                                                     ratio=0, consistency=0, aux=0))):
        model.zero_grad(set_to_none=True)
        t = make_targets(depth, mask, dmin, dmax, cfg, model.log_min, model.log_max)
        with amp_ctx(x.device):
            out = model(x, queries=t['recovery_queries'], extra_queries=t['supervision_queries'])
        out['S'].retain_grad()
        terms = compute_losses(model, out, t, cfg)
        terms['total'].backward()
        norms = group_grad_norms(model)
        s_grad = float(out['S'].grad.abs().sum()) if out['S'].grad is not None else 0.0
        need = [k for k in ('query.distance', 'query.film0', 'query.blocks', 'query.coef', 'query.out', 'mixture')
                if k in norms]
        passed = all(norms[k] > 0 and math.isfinite(norms[k]) for k in need) and s_grad > 0
        results[key] = {'grad_norms': norms, 'grad_wrt_S_abs_sum': s_grad, 'required_nonzero': need, 'pass': passed}
        ok &= passed
    model.zero_grad(set_to_none=True)
    rep.add(f'2_3_gradient_flow_{tag}', ok, **results,
            note='3 uses ONLY l1log on the refined depth, so any gradient in the query modules came back through the curve fit')


def overfit(rep: Report, args, head: str, data, device) -> tuple[DepthModelV2, list[dict]]:
    x, depth, mask, dmin, dmax = data
    model = build(args, head, device)
    if args.overfit_init and args.init_from:
        init_from_checkpoint(model, Path(args.init_from).expanduser(), log=lambda *_: None)
    model.set_backbone_trainable(0)            # stage-2 setting: frozen backbone, all new layers train
    model.train()
    lcfg = LossConfig(**ABLATIONS[ablation_for(head)]['loss'])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.overfit_lr, weight_decay=0.0)
    g = torch.Generator(device='cpu').manual_seed(0)
    history = []
    N, B, steps = x.shape[0], args.overfit_batch, args.overfit_steps
    t0 = time.time()
    for step in range(steps + 1):
        if step % max(1, steps // 10) == 0 or step == steps:
            ev = evaluate_set(model, x, depth, mask)
            history.append({'step': step, **ev, 'elapsed_s': round(time.time() - t0, 1)})
            print(f'  [{head}] step {step}: {json.dumps(ev)}', flush=True)
        if step == 5 and model.is_query_head:
            check_gradients(rep, model, lcfg, x[:B], depth[:B], mask[:B], dmin[:B], dmax[:B], f'{head}_after_5_steps')
        if step == steps:
            break
        if model.is_query_head:  # same softmin schedule as the trainer: 0.3 -> 0.1 over the first 30%
            p = min(1.0, step / max(1, 0.3 * steps))
            model.fit_sigma_train = 0.1 + 0.2 * 0.5 * (1 + math.cos(math.pi * p))
        lr = args.overfit_lr * min(1.0, (step + 1) / 20)
        for group in opt.param_groups:
            group['lr'] = lr
        idx = torch.randperm(N, generator=g)[:B].to(device)
        t = make_targets(depth[idx], mask[idx], dmin[idx], dmax[idx], lcfg, model.log_min, model.log_max,
                         queries=model.is_query_head or lcfg.ratio > 0)
        with amp_ctx(device):
            out = model(x[idx], queries=t['recovery_queries'], extra_queries=t['supervision_queries']) \
                if model.is_query_head else model(x[idx])
        terms = compute_losses(model, out, t, lcfg)
        opt.zero_grad(set_to_none=True)
        terms['total'].backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    first, last = history[0], history[-1]
    ok = (last['ratio_mse'] < 0.5 * first['ratio_mse'] and last['fit_abs_rel'] < 0.5 * first['fit_abs_rel']
          and last['refined_abs_rel'] < 0.5 * first['refined_abs_rel'])
    rep.add(f'6_overfit_{head}', ok if head in ('query', 'mixture') else None, images=N, steps=steps,
            first=first, last=last, history=history,
            criterion='ratio-map MSE, curve-fit AbsRel and refined AbsRel each fall below half their initial value')
    return model, history


@torch.no_grad()
def query_dependence_and_shortcut(rep: Report, model, x, depth, mask, head: str) -> None:
    """1 + shortcut diagnostics, on the overfit model and its training crops."""
    model.eval()
    xs, gt, m = x[:4], depth[:4], mask[:4]
    sh = model.shared_features(xs)
    res = {}
    # (1a) per-pixel |dS/dlog q| by a central difference in log q (S never mixes queries, so this is exact
    # up to O(eps^2) and does not cancel between pixels nearer and farther than q)
    q = model.default_queries(xs.shape[0], 32, xs.device)
    eps = 0.02
    dS = (model.query_responses(sh, q * math.exp(eps)) - model.query_responses(sh, q * math.exp(-eps))) / (2 * eps)
    res['mean_abs_dS_dlogq_per_pixel'] = float(dS.abs().mean())
    S = model.query_responses(sh, q)
    res['S_std_across_queries'] = float(S.std(1).mean())
    fit = model.recover(S, q)
    base = F.interpolate(fit['log_depth'].clamp(model.log_min, model.log_max), gt.shape[-2:], mode='bilinear',
                         align_corners=False)
    abs_rel = mean_of(depth_metrics(base[:, 0].exp(), gt[:, 0], m[:, 0])).get('abs_rel')
    # (1b) permuted query labels: S was computed for q_i but the fit is told q_pi(i)
    perm = torch.randperm(q.shape[1], generator=torch.Generator().manual_seed(0))
    wrong = model.recover(S, q[:, perm])['log_depth'].clamp(model.log_min, model.log_max)
    wrong = F.interpolate(wrong, gt.shape[-2:], mode='bilinear', align_corners=False)
    res['fit_abs_rel'] = abs_rel
    res['fit_abs_rel_with_permuted_query_labels'] = mean_of(depth_metrics(wrong[:, 0].exp(), gt[:, 0], m[:, 0])).get('abs_rel')
    ok = res['S_std_across_queries'] > 0.05 and res['fit_abs_rel_with_permuted_query_labels'] > 2 * abs_rel
    if 'mean_abs_dS_dlogq_per_pixel' in res:
        ok &= res['mean_abs_dS_dlogq_per_pixel'] > 1e-3
    rep.add(f'1_query_dependence_{head}', ok, **res,
            criterion='responses vary across queries (std > 0.05), dS/dlog q > 1e-3, and permuting the query labels at '
                      'least doubles the fit error')

    # Shortcut diagnostics -------------------------------------------------
    diag = {}
    # accuracy vs number of queries
    sweep = {}
    for Q in (1, 2, 4, 8, 16, 32, 64, 128):
        qq = model.default_queries(xs.shape[0], Q, xs.device) if Q > 1 else torch.full((xs.shape[0], 1), 3.0, device=xs.device)
        SS = model.query_responses(sh, qq)
        row = {}
        for hard in (False, True):
            u = model.recover(SS, qq, hard=hard)['log_depth'].clamp(model.log_min, model.log_max)
            u = F.interpolate(u, gt.shape[-2:], mode='bilinear', align_corners=False)
            row['hard' if hard else 'soft'] = mean_of(depth_metrics(u[:, 0].exp(), gt[:, 0], m[:, 0])).get('abs_rel')
        sweep[Q] = row
    diag['fit_abs_rel_vs_query_count'] = sweep
    # curve residual: how far are the learned responses from the nearest ideal (single-depth) curve?
    Sg = F.interpolate(S, gt.shape[-2:], mode='bilinear', align_corners=False)
    lq = q.float().log()[:, :, None, None]
    lgt = gt.clamp_min(1e-6).log()
    target = torch.exp(-(lq - lgt).abs())
    zhat = base
    on_fit = torch.exp(-(lq - zhat).abs())
    valid = (m & (gt > 0))
    vm = valid.expand_as(Sg)
    resid = ((Sg - on_fit).square().mean(1, keepdim=True))       # E_min at full res, per pixel
    err = (zhat - lgt).abs()
    mse_gt = float((Sg - target).square()[vm].mean())
    mse_fit = float((Sg - on_fit).square()[vm].mean())
    from .losses import depth_edges
    edges, _ = depth_edges(torch.where(valid, lgt, torch.zeros_like(lgt)), valid, 0.1)
    band = F.max_pool2d(edges.float(), 5, 1, 2) > 0
    r, e = resid[valid], err[valid]
    if r.numel() > 10:
        rr = r.argsort().argsort().float()
        er = e.argsort().argsort().float()
        spearman = float(((rr - rr.mean()) * (er - er.mean())).mean() / (rr.std() * er.std() + 1e-12))
    else:
        spearman = float('nan')
    diag.update({
        'ratio_mse_vs_gt_curve': mse_gt,
        'ratio_mse_vs_own_best_fit_curve': mse_fit,
        'curve_residual_mean': float(r.mean()) if r.numel() else None,
        'curve_residual_near_edges': float(resid[valid & band].mean()) if (valid & band).any() else None,
        'curve_residual_away_from_edges': float(resid[valid & ~band].mean()) if (valid & ~band).any() else None,
        'spearman_residual_vs_abs_log_error': spearman,
        'fraction_pixels_residual_gt_1e-3': float((r > 1e-3).float().mean()) if r.numel() else None,
    })
    if head == 'mixture' and 'weights' in sh:
        w = sh['weights']
        diag['mixture_effective_components'] = float((1 / w.square().sum(1)).mean())
    diag['interpretation'] = (
        'If the residual to the best ideal curve is ~0 everywhere, the learned responses are equivalent to one scalar '
        'depth per pixel (no extra capacity is being used). A residual that is larger near depth edges and correlates '
        'with depth error means the responses encode multiple hypotheses there; it does NOT by itself show calibrated '
        'uncertainty. Accuracy that keeps improving with more queries means the queries add information to the fit.')
    rep.add(f'shortcut_diagnostics_{head}', None, **diag)
    model.train()


@torch.no_grad()
def plots(rep: Report, model, x, depth, mask, names, head: str) -> None:
    """7: learned S(q) curves for pixels at several GT depths, and similarity maps for a few queries."""
    model.eval()
    out_dir = rep.out / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)
    qs = torch.exp(torch.linspace(LOG_MIN, LOG_MAX, 96, device=x.device))
    files = []
    for i in range(min(x.shape[0], args_plot_images)):
        xs, gt, m = x[i:i + 1], depth[i:i + 1], mask[i:i + 1]
        sh = model.shared_features(xs)
        S = model.query_responses(sh, qs[None])                                   # (1,96,h,w)
        fit = model.recover(model.query_responses(sh, model.default_queries(1, 32, x.device)), model.default_queries(1, 32, x.device))
        H, W = gt.shape[-2:]
        valid = (m[0, 0] & (gt[0, 0] > 0)).flatten()
        if valid.sum() < 10:
            continue
        flat_gt = gt[0, 0].flatten()
        vals = flat_gt[valid]
        tiles = []
        for qtl in (0.05, 0.25, 0.5, 0.75, 0.95):
            target = torch.quantile(vals.float(), qtl)
            pix = torch.nonzero(valid & ((flat_gt - target).abs() <= (flat_gt - target).abs()[valid].min() + 1e-6))[0]
            s_pred = sample_maps(S, pix[None], (H, W))[0, :, 0].cpu().numpy()
            z = float(flat_gt[pix])
            zhat = float(sample_maps(fit['log_depth'], pix[None], (H, W))[0, 0, 0].exp())
            q_np = qs.cpu().numpy()
            tiles.append(plot_curves([(q_np, s_pred, COLORS[0], 'learned S(q)', False),
                                      (q_np, np.minimum(q_np / z, z / q_np), COLORS[2], f'ideal, GT z={z:.2f} m', True),
                                      (q_np, np.minimum(q_np / zhat, zhat / q_np), COLORS[3], f'ideal at fit {zhat:.2f} m', True)],
                                     f'{names[i]} px {int(pix)} (GT q{int(qtl * 100)})'))
        path = out_dir / f'curves_{head}_{i}.png'
        cv2.imwrite(str(path), grid_image(tiles, 3))
        files.append(str(path))
        # similarity maps at GT depth quantiles, learned vs target
        rgb = ((xs[0].permute(1, 2, 0).cpu().numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255)
        tiles = [cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)]
        sel = torch.quantile(vals.float(), torch.tensor([0.1, 0.5, 0.9], device=x.device))
        SS = F.interpolate(model.query_responses(sh, sel[None]), (H, W), mode='bilinear', align_corners=False)[0].cpu().numpy()
        g = gt[0, 0].cpu().numpy()
        for k, qv in enumerate(sel.tolist()):
            tgt = np.where(g > 0, np.minimum(qv / np.maximum(g, 1e-6), np.maximum(g, 1e-6) / qv), 0)
            tiles += [gray(SS[k], f'learned S, q={qv:.2f} m'), gray(tgt, f'target, q={qv:.2f} m')]
        path = out_dir / f'maps_{head}_{i}.png'
        cv2.imwrite(str(path), grid_image(tiles, 7))
        files.append(str(path))
    rep.add(f'7_visualizations_{head}', None, files=files)
    model.train()


args_plot_images = 3


@torch.no_grad()
def boundary_check(rep: Report, model, x, depth, mask, val_splits, head: str, device) -> None:
    """8: boundary accuracy of the refined depth vs the curve-fit depth it starts from."""
    model.eval()

    def compare(xs, gt, m, valid_hw=None, input_hw=None):
        with amp_ctx(device):
            out = model(xs)
        size = gt.shape[-2:]
        if valid_hw is None:
            fit, ref = out['coarse_log_depth'].float().exp(), out['depth'].float()
        else:
            fit = restore_map(out['coarse_log_depth'], input_hw, valid_hw, size).exp()
            ref = restore_map(out['log_depth'], input_hw, valid_hw, size).exp()
        return boundary_metrics(fit[:, 0], gt[:, 0], m[:, 0]), boundary_metrics(ref[:, 0], gt[:, 0], m[:, 0])

    res = {}
    f_rows, r_rows = [], []
    for s in range(0, x.shape[0], 4):
        a, b = compare(x[s:s + 4], depth[s:s + 4], mask[s:s + 4])
        f_rows += a
        r_rows += b
    res['overfit_set'] = {'fit': mean_of(f_rows), 'refined': mean_of(r_rows)}
    held_f, held_r = [], []
    for split in val_splits:
        ds = ValDataset(split, model.config.input_short_side)
        for i in range(min(len(ds), 8)):
            item = ds[i]
            rgb = item['rgb'][None].to(device).float() / 255
            xs, valid = prepare_input(rgb, model.config.input_short_side, model.patch)
            gt = item['depth'][None].to(device)
            a, b = compare(xs, gt, item['mask'][None].to(device), valid, xs.shape[-2:])
            held_f += a
            held_r += b
    res['held_out_val'] = {'fit': mean_of(held_f), 'refined': mean_of(held_r)}
    of, orf = res['overfit_set']['fit'], res['overfit_set']['refined']
    ok = None
    if of and orf:
        ok = orf['edge_abs_rel'] <= of['edge_abs_rel'] * 1.02 and orf['edge_f1'] >= of['edge_f1'] - 0.02
    rep.add(f'8_boundaries_{head}', ok, **res,
            criterion='on the overfit set the refiner does not worsen edge AbsRel (>2%) or edge F1 (>0.02); held-out '
                      'numbers after a tiny overfit are reported for information only')
    model.train()


def benchmark(rep: Report, args, device) -> None:
    """9: memory and throughput (training step in stage-3 mode; inference split into shared vs per-query)."""
    if device.type != 'cuda':
        rep.add('9_gpu_memory_throughput', None, note='skipped: not on CUDA')
        return
    from torch.utils.flop_counter import FlopCounterMode
    from .train import micro_step
    res = {}
    H, W = args.crop
    for head in args.bench_heads.split(','):
        for qr, qs in ((24, 16), (8, 8), (48, 16)) if head in ('query', 'mixture') else ((24, 16),):
            key = f'train_{head}_Q{qr}+{qs}_batch{args.bench_batch}'
            model = opt = None
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                model = build(args, head, device, grad_checkpointing=args.grad_ckpt)
                model.set_backbone_trainable(-1)
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0, fused=True)
                lcfg = dataclasses.replace(LossConfig(**ABLATIONS[ablation_for(head)]['loss']), recovery_queries=qr,
                                           domain_queries=qs // 4, near_queries=qs // 4, edge_queries=qs // 4, pair_queries=qs // 4)
                B = args.bench_batch
                batch = {'rgb': torch.randint(0, 255, (B, 3, H, W), dtype=torch.uint8),
                         'depth': torch.exp(torch.rand(B, 1, H, W) * 4 - 1), 'mask': torch.ones(B, 1, H, W, dtype=torch.bool),
                         'dmin': torch.full((B,), 0.1), 'dmax': torch.full((B,), 50.0)}
                times = []
                for i in range(6):
                    sync(device)
                    t0 = time.perf_counter()
                    micro_step(model, model, batch, device, True, lcfg, 1.0, True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    sync(device)
                    if i >= 2:
                        times.append(time.perf_counter() - t0)
                res[key] = {'step_s': float(np.median(times)), 'images_per_s_per_gpu': B / float(np.median(times)),
                            'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30,
                            'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2**30,
                            'params': count_parameters(model)}
            except torch.cuda.OutOfMemoryError as error:
                res[key] = {'error': f'out of memory: {str(error)[:200]}'}
            finally:
                model = opt = None
                torch.cuda.empty_cache()
            print(f'  {key}: {json.dumps(res[key], default=float)[:300]}', flush=True)
    # inference: shared (backbone + decoder, once per image) vs per-query cost
    for head in ('query', 'mixture', 'direct'):
        model = build(args, head, device).eval()
        x = torch.randn(1, 3, 392, 518, device=device)
        with torch.no_grad(), amp_ctx(device):
            for _ in range(3):
                sh = model.shared_features(x)
            sync(device)
            t0 = time.perf_counter()
            for _ in range(10):
                sh = model.shared_features(x)
            sync(device)
            shared_ms = (time.perf_counter() - t0) * 100
            with FlopCounterMode(display=False) as fc:
                model.shared_features(x)
            row = {'shared_ms': shared_ms, 'shared_gflops': fc.get_total_flops() / 1e9,
                   'params': count_parameters(model)}
            if model.is_query_head:
                for Q in (1, 8, 32, 64, 128):
                    q = model.default_queries(1, Q, device)
                    torch.cuda.reset_peak_memory_stats(device)
                    for _ in range(3):
                        model.recover(model.query_responses(sh, q), q)
                    sync(device)
                    t0 = time.perf_counter()
                    for _ in range(10):
                        model.recover(model.query_responses(sh, q), q)
                    sync(device)
                    decode_ms = (time.perf_counter() - t0) * 100
                    with FlopCounterMode(display=False) as fc:
                        model.recover(model.query_responses(sh, q), q)
                    row[f'Q{Q}'] = {'decode_and_fit_ms': decode_ms,
                                    'gflops': fc.get_total_flops() / 1e9,
                                    'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30}
            sync(device)
            t0 = time.perf_counter()
            for _ in range(10):
                model(x)
            sync(device)
            row['full_forward_ms_default_queries'] = (time.perf_counter() - t0) * 100
        res[f'inference_{head}_392x518'] = row
        print(f'  inference {head}: {json.dumps(row, default=float)[:400]}', flush=True)
        del model
        torch.cuda.empty_cache()
    rep.add('9_gpu_memory_throughput', None, **res,
            note='FlopCounterMode counts matmul/conv/attention FLOPs only (not elementwise ops); times are medians on '
                 'one GPU with bf16 autocast')


# ----------------------------------------------------------------------------

def main(argv=None) -> int:
    import os
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path(os.environ.get('MAX_DATA', Path.home() / 'vo_max' / 'data')))
    p.add_argument('--backbone', default='large', choices=('small', 'base', 'large', 'giant'))
    p.add_argument('--backbone-depth', type=int, help='truncate backbone blocks (quick tests)')
    p.add_argument('--no-pretrained', action='store_true')
    p.add_argument('--init-from', help='older V2 checkpoint, e.g. ~/vo_max/runs/teacher_v2/checkpoints/best_infer.pt (read only)')
    p.add_argument('--overfit-init', action='store_true', help='start the overfit models from --init-from')
    p.add_argument('--heads', default='query,mixture,direct', help='heads to overfit (query first)')
    p.add_argument('--overfit-images', type=int, default=8, help='per dataset (DIODE split between indoor/outdoor)')
    p.add_argument('--overfit-steps', type=int, default=400)
    p.add_argument('--overfit-batch', type=int, default=4)
    p.add_argument('--overfit-lr', type=float, default=5e-4)
    p.add_argument('--crop', default='336x448')
    p.add_argument('--bench-heads', default='query,direct')
    p.add_argument('--bench-batch', type=int, default=4)
    p.add_argument('--grad-ckpt', action='store_true', help='backbone activation checkpointing in the benchmark')
    p.add_argument('--skip', default='', help='comma list of check numbers to skip, e.g. 9,10')
    p.add_argument('--device')
    p.add_argument('--allow-cpu', action='store_true')
    p.add_argument('--seed', type=int, default=17)
    a = p.parse_args(argv)
    a.crop = tuple(int(v) for v in a.crop.lower().split('x'))
    skip = {s.strip() for s in a.skip.split(',') if s.strip()}
    if a.device:
        device = torch.device(a.device)
        if device.type == 'cpu' and not a.allow_cpu:
            raise SystemExit('--device cpu requires --allow-cpu')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        raise SystemExit('CUDA is not available; pass --device cpu --allow-cpu for a (slow) CPU run')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    rep = Report(a.out)
    rep.data['args'] = {k: str(v) for k, v in vars(a).items()}
    rep.data['torch'] = torch.__version__
    rep.data['device'] = str(device) + (f' ({torch.cuda.get_device_name(device)})' if device.type == 'cuda' else '')

    def guarded(name, fn, *fa):
        try:
            return fn(*fa)
        except Exception as error:  # record and continue with the other checks
            rep.add(name, False, error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:])
            return None

    if '4' not in skip:
        guarded('4_ideal_curve_reconstruction', check_ideal_reconstruction, rep)
    if '5' not in skip:
        guarded('5_numerical_stability', check_numerics, rep, device)
    if '10' not in skip:
        guarded('10_checkpoint_init_and_reload', check_init_and_reload, rep, a, device)
    if not skip >= {'1', '2', '3', '6', '7', '8'}:
        batch, names, val_splits, info = load_tiny_set(a.data_root, a.overfit_images, a.crop, a.seed)
        rep.data['overfit_images'] = names
        rep.data['data_info'] = info
        data = to_inputs(batch, device)
        for head in [h.strip() for h in a.heads.split(',') if h.strip()]:
            res = guarded(f'6_overfit_{head}', overfit, rep, a, head, data, device)
            if res is None:
                continue
            model, _ = res
            if model.is_query_head:
                x, depth, mask, dmin, dmax = data
                guarded(f'2_3_gradient_flow_{head}_final', check_gradients, rep, model,
                        LossConfig(**ABLATIONS[ablation_for(head)]['loss']), x[:4], depth[:4], mask[:4], dmin[:4], dmax[:4],
                        f'{head}_final')
                guarded(f'1_query_dependence_{head}', query_dependence_and_shortcut, rep, model, x, depth, mask, head)
                guarded(f'7_visualizations_{head}', plots, rep, model, x, depth, mask, names, head)
            guarded(f'8_boundaries_{head}', boundary_check, rep, model, data[0], data[1], data[2], val_splits, head, device)
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    if '9' not in skip:
        guarded('9_gpu_memory_throughput', benchmark, rep, a, device)
    rep.data['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    rep.data['failed'] = rep.failed
    rep.save()
    print(f'report: {a.out / "report.md"}; failed: {rep.failed or "none"}', flush=True)
    return 1 if rep.failed else 0


if __name__ == '__main__':
    sys.exit(main())
