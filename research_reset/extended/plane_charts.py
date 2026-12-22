"""E011: exact parameter-matched screen of local inverse-depth surface charts."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import measure, write_csv
from research_reset.architecture_v1.s11.data import normal_from_depth
from research_reset.architecture_v1.s12.analysis.diagnostics import masked_jumps
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .replay import within


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E011'
SEEDS = (11117, 27311, 61817)
ARMS = ('ordinary', 'constant', 'plane')
STEPS = 160
BATCH = 8
H, W = 48, 64
CELL = 4


class ChartNet(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.head = nn.Conv2d(32, 3 * CELL**2, 1)
        y, x = torch.meshgrid(torch.linspace(-1, 1, CELL), torch.linspace(-1, 1, CELL), indexing='ij')
        basis = torch.stack((torch.ones_like(x), x, y), dim=-1).reshape(-1, 3)
        eye = torch.eye(CELL**2)
        if arm == 'plane':
            projection = basis @ torch.linalg.pinv(basis)
        elif arm == 'constant':
            projection = torch.full_like(eye, 1 / CELL**2)
        elif arm == 'ordinary':
            projection = eye
        else:
            raise ValueError(f'Unknown readout: {arm}')
        self.register_buffer('chart', .125 * eye + .875 * projection)

    def forward(self, image):
        latent = self.head(self.backbone(image))
        n, _, h, w = latent.shape
        subpixels = latent.reshape(n, 3, CELL**2, h, w)
        surfaces = F.softplus(subpixels[:, :2]) + .03
        surfaces = torch.einsum('ij,bcjhw->bcihw', self.chart, surfaces).clamp_min(.02)
        mix = subpixels[:, 2].sigmoid()
        inverse_depth = mix * surfaces[:, 0] + (1 - mix) * surfaces[:, 1]
        return F.pixel_shuffle(inverse_depth, CELL).reciprocal()


def scenes(seed, family, size):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:H, :W].astype(np.float32)
    xx = 2*(x+.5)/W - 1
    yy = 2*(y+.5)/W - H/W
    rgb, depth, support, cameras, metadata = [], [], [], [], []
    for i in range(size):
        wide = family == 'fov_texture_shift'
        focal_limits = (.8, 1.25)
        if wide:
            focal_limits = (.57, .78) if i % 2 else (1.38, 1.8)
        focal = float(rng.uniform(*focal_limits))
        u, v = xx / focal, yy / focal
        near = float(rng.uniform(.76, 1.28)) + rng.uniform(-.13, .13)*u + rng.uniform(-.16, .16)*v
        far = float(rng.uniform(.26, .51)) + rng.uniform(-.055, .055)*u + rng.uniform(-.07, .07)*v
        curved = family == 'curved'
        if curved:
            near += .10 * np.sin(16*u + i) * np.cos(14*v)
            far += .055 * np.sin(14*u) * np.sin(15*v + i)
        angle, shift = rng.uniform(-math.pi, math.pi), rng.uniform(-.31, .31)
        side = xx*np.cos(angle) + yy*np.sin(angle) - shift
        foreground = side > 0
        if i % 3 == 1:
            foreground = (xx-shift)**2 + 1.3*(yy+.1*np.sin(angle))**2 < rng.uniform(.17, .36)
        rho = np.where(foreground, near, far).astype(np.float32)
        if float(rho.min()) <= .02:
            raise ArithmeticError('Invalid synthetic ray intersection')
        phase = rng.uniform(0., 2*math.pi, 3)
        if wide:
            texture = (.12*np.sin(22*xx + phase[0])*np.sin(18*yy + phase[1])
                       + .08*np.cos(23*(xx+yy) + phase[2]))
        else:
            texture = .06*np.sin(9*xx + 6*yy + phase[0]) + .055*np.cos(13*yy + phase[2])
        noise = rng.normal(0., .05, size=(3, H, W))
        radiance = np.stack((.12 + .56*rho + .5*texture,
                             .48 + (.15 + rng.uniform(-.06, .06))*(2*foreground.astype(np.float32)-1) + texture,
                             .48 + .9*texture + rng.uniform(-.12, .12)*rho))
        image = np.clip(radiance + noise, 0., 1.).astype(np.float32)
        valid = np.ones_like(foreground)
        if i % 3 == 1:
            valid = rng.random((H, W)) < .25
        elif i % 3 == 2:
            valid = (y.astype(np.int32) % 4 == i % 4)
        rgb.append(image)
        depth.append(1/rho)
        support.append(valid)
        cameras.append(np.array([[focal/2, 0., .5], [0., focal*W/(2*H), .5], [0., 0., 1.]], np.float32))
        metadata.append(dict(fov_degrees=math.degrees(2*math.atan(1/focal)), curved=curved, texture_shift=wide))
    return (torch.from_numpy(np.stack(rgb)), torch.from_numpy(np.stack(depth))[:, None],
            torch.from_numpy(np.stack(support))[:, None], cameras, metadata)


def weights_hash(model):
    h = hashlib.sha256()
    for param in model.parameters():
        h.update(param.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def checkpoint(path, **saved):
    pending = path.with_suffix('.part')
    torch.save(saved, pending)
    pending.replace(path)


def train(arm, seed, training, plan, start, *, model_factory=ChartNet, scratch=SCRATCH):
    torch.manual_seed(seed)
    model = model_factory(arm)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    draw = torch.Generator().manual_seed(seed + 91)
    init_hash = weights_hash(model)
    trace = []
    state_path = scratch / f'{arm}-{seed}.pt'
    first = 0
    if state_path.exists():
        state = torch.load(state_path, weights_only=True, map_location='cpu')
        if state['plan'] != plan or state['init_hash'] != init_hash:
            raise ValueError('Mismatched E011 checkpoint identity')
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        draw.set_state(state['rng'])
        first, trace = state['step'], state['trace']
    rgb, gt, support, _, _ = training
    for step in range(first+1, STEPS+1):
        if time.monotonic() - start > 360:
            checkpoint(state_path, plan=plan, init_hash=init_hash, step=step-1, trace=trace,
                       weights=model.state_dict(), optimizer=optimizer.state_dict(), rng=draw.get_state())
            raise TimeoutError('Reached six-minute chart training CPU ceiling')
        idx = torch.randint(len(rgb), (BATCH,), generator=draw)
        pred = model(rgb[idx])
        target, mask = gt[idx], support[idx]
        loss = F.smooth_l1_loss(pred.log(), target.log(), beta=.10, reduction='none')
        loss = ((loss*mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3))).mean()
        if not bool(torch.isfinite(loss)):
            raise ArithmeticError('Nonfinite train loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
        if step % 80 == 0:
            checkpoint(state_path, plan=plan, init_hash=init_hash, step=step, trace=trace,
                       weights=model.state_dict(), optimizer=optimizer.state_dict(), rng=draw.get_state())
            print(f'{arm} seed {seed}, step {step}: {trace[-1]:.5f}', flush=True)
    return model, init_hash, parameters, state_path


def score(pred, gt, camera):
    valid = np.isfinite(pred) & (pred > 0)
    if not valid.all():
        raise ArithmeticError('Invalid synthetic prediction')
    scores = measure(pred, gt, valid, dense=False)
    p = masked_jumps(pred, valid) > .1
    g = masked_jumps(gt, valid) > .1
    precision = float(within(g, 1)[p].mean()) if p.any() else 0.
    recall = float(within(p, 1)[g].mean()) if g.any() else 0.
    pn = normal_from_depth(pred, camera).numpy()
    gn = normal_from_depth(gt, camera).numpy()
    interior = ~within(g, 1) & np.isfinite(pn).all(-1) & np.isfinite(gn).all(-1)
    a, b = pn[interior], gn[interior]
    cos = (a*b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)).clip(min=1e-9)
    scores.update(edge_precision=precision, edge_recall=recall,
                  edge_f1=2 * precision * recall / max(precision+recall, 1e-9),
                  normal_mae_deg=float(np.degrees(np.arccos(np.clip(cos, -1., 1.))).mean()),
                  normal_pixels=len(a), score_pixels=int(valid.sum()))
    return scores


def summarize(rows, contrast_arm='plane', controls=('ordinary', 'constant'), extra_metrics=()):
    grouped = defaultdict(dict)
    metrics = ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'edge_precision', 'edge_recall', 'edge_f1',
               'wide_error', 'normal_mae_deg', *extra_metrics)
    for r in rows:
        grouped[r['arm'], r['family']][r['seed'], r['scene']] = r
    summary, changes = [], []
    for (arm, family), records in grouped.items():
        summary.append(dict(arm=arm, family=family, seeds=len(SEEDS), scenes=24,
                            **{key: np.mean([r[key] for r in records.values()]) for key in metrics}))
        if arm != contrast_arm:
            continue
        rng = np.random.default_rng(71117)
        scenes_draw = rng.integers(24, size=(4000, 24))
        seed_draw = rng.integers(len(SEEDS), size=(4000, len(SEEDS)))
        for control in controls:
            base = grouped[control, family]
            for metric in metrics:
                d = np.array([records[s, i][metric] - base[s, i][metric]
                              for s in SEEDS for i in range(24)]).reshape(len(SEEDS), 24)
                lo, hi = np.quantile(d[seed_draw[:, :, None], scenes_draw[:, None, :]].mean(axis=(1, 2)), [.025, .975])
                changes.append(dict(arm=arm, ref=control, family=family, metric=metric, delta=d.mean(), low=lo, high=hi))
    return summary, changes


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    compat.install()
    out = HERE / 'experiments' / 'E011'
    if (out / 'done.json').exists():
        raise FileExistsError('E011 is already complete')
    start = time.monotonic()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    plan = dict(protocol_sha256=sha256_file(out / 'protocol.md'), code_identity=code_identity(),
                snapshot_sha256=sha256_file(args.snapshot), torch=str(torch.__version__), height=H, width=W,
                train_scenes=64, seeds=list(SEEDS), batch=BATCH, steps=STEPS, device='cpu')
    save(out / 'plan.json', plan)
    training = scenes(18773, 'training', 64)
    panels = {name: scenes(seed, name, 24) for seed, name in
              zip((21429, 93161, 13271), ('familiar', 'fov_texture_shift', 'curved'))}
    rows, identities = [], []
    for arm in ARMS:
        for seed in SEEDS:
            model, init, params, path = train(arm, seed, training, plan, start)
            identities.append(dict(arm=arm, seed=seed, initial_parameters=init, params=params,
                                   checkpoint=str(path), sha256=sha256_file(path)))
            with torch.inference_mode():
                for (family, (rgb, gt, _, k, attributes)) in panels.items():
                    z = model(rgb)[:, 0].numpy()
                    for i, prediction in enumerate(z):
                        rows.append(dict(arm=arm, seed=seed, family=family, scene=i, regime='synthetic_U',
                                         **attributes[i], **score(prediction, gt[i, 0].numpy(), k[i])))
    if len({r['params'] for r in identities}) != 1 or any(
            len({r['initial_parameters'] for r in identities if r['seed'] == seed}) != 1 for seed in SEEDS):
        raise ValueError('Ordinary and chart arms are not parameter-matched at initialization')
    summary, paired = summarize(rows)
    for name, data in (('per_scene', rows), ('summary', summary), ('paired_changes', paired)):
        write_csv(out / f'{name}.csv', data)
    save(out / 'done.json', dict(plan, status='complete', rows=len(rows), runs=identities,
                                 wall_seconds=time.monotonic() - start,
                                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
