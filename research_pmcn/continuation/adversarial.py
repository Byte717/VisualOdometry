"""H05: failure-driven curriculum for physically rendered metric RGB-D."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .run import RUNS, append_event, check, save
from .resources import guard_thermal

HEIGHT, WIDTH = 48, 64
CELLS = ('ordinary', 'wide', 'narrow', 'deep', 'wide_deep', 'low_camera',
         'high_camera', 'moved_objects', 'new_palette', 'occluding', 'dark', 'bright')
HOLDOUT = ('ordinary', 'wide_deep', 'new_palette', 'occluding', 'extreme_fov', 'deep_relayout')


def render(seed, cell):
    """Analytic ray/box renderer with metric scene parameters in metres."""
    rng = np.random.default_rng(seed)
    f_lo, f_hi, d_lo, d_hi, e_lo, e_hi = .73, 1.05, 5., 9., 1.20, 1.70
    if cell in ('wide', 'wide_deep'):
        f_lo, f_hi = .46, .68
    if cell == 'narrow':
        f_lo, f_hi = 1.13, 1.50
    if cell == 'extreme_fov':
        f_lo, f_hi = .34, .44
    if cell in ('deep', 'wide_deep', 'deep_relayout'):
        d_lo, d_hi = 12., 22.
    if cell == 'low_camera':
        e_lo, e_hi = .75, 1.15
    if cell == 'high_camera':
        e_lo, e_hi = 1.85, 2.50
    f = WIDTH * rng.uniform(f_lo, f_hi)
    eye = rng.uniform(e_lo, e_hi)
    far = rng.uniform(d_lo, d_hi)
    half_width = rng.uniform(2.2, 4.6)
    cy = HEIGHT / 2 + rng.uniform(-.08, .08) * HEIGHT
    cx = WIDTH / 2 + rng.uniform(-.08, .08) * WIDTH
    vv, uu = np.mgrid[:HEIGHT, :WIDTH] + .5
    ray = np.stack(((uu - cx) / f, (vv - cy) / f, np.ones_like(uu)), -1)
    ray = np.where(np.abs(ray) < 1e-8, 1e-8, ray)
    hit_depth = np.full((HEIGHT, WIDTH), np.inf)
    rgb = np.zeros((HEIGHT, WIDTH, 3))

    def box(lo, hi, colour, pattern=False):
        a, b = np.asarray(lo) / ray, np.asarray(hi) / ray
        entry = np.minimum(a, b)
        z = entry.max(axis=-1)
        visible = (z > 0) & (z < np.maximum(a, b).min(axis=-1)) & (z < hit_depth)
        idx = entry[visible].argmax(axis=-1)
        intensity = np.array([.72, .97, .87])[idx]
        if pattern:
            p = ray[visible] * z[visible, None]
            intensity = intensity * (.85 + .15 * ((np.floor(p[:, 0]) + np.floor(p[:, 2])) % 2))
        hit_depth[visible] = z[visible]
        rgb[visible] = np.asarray(colour) * intensity[:, None]

    wall = rng.uniform(.52, .92, 3)
    floor = rng.uniform(.35, .65, 3)
    ceil = -.9 - rng.uniform(.3, 1.0)
    box([-half_width - 1, eye, .05], [half_width + 1, eye + .2, far + .25], floor, True)
    box([-half_width - 1, ceil - .25, .05], [half_width + 1, ceil, far + .25], wall * 1.08)
    box([-half_width - .20, ceil, .05], [-half_width, eye, far + .25], wall * .93)
    box([half_width, ceil, .05], [half_width + .20, eye, far + .25], wall * .94)
    box([-half_width - .1, ceil - .1, far], [half_width + .1, eye + .1, far + .25], wall)

    # Reference objects carry ordinary size statistics, with random variation.
    # Material swaps decouple those statistics from the nominal colour.
    paint = np.array([[.27,.49,.65], [.70,.41,.24], [.47,.64,.29]])
    if cell == 'new_palette':
        paint = paint[[2,0,1]]
    for i in range(10):
        z = rng.uniform(1.0, far - .9)
        if cell == 'occluding' and i < 3:
            z = rng.uniform(.55, 1.7)
        x = rng.uniform(-.9, .9) * half_width
        label = i % 3
        nominal = np.array([.50, 1.0, 1.65])[label]
        height = nominal * rng.uniform(.82, 1.15)
        width = height * rng.uniform(.32,.78)
        if cell in ('moved_objects', 'deep_relayout'):
            x *= .4
            z = min(far - .8, z * .45 + .7)
        box([x - width, eye - height, z], [x + width, eye, z + .7 * width],
            paint[label] * rng.uniform(.73, 1.19))
    if not np.isfinite(hit_depth).all():
        raise ArithmeticError('Room failed to enclose every image ray')
    illumination = rng.uniform(.88, 1.12) * {'dark': .63, 'bright': 1.37}.get(cell, 1.)
    rgb = rgb * illumination + rng.normal(0, .009, rgb.shape)
    rgb = np.moveaxis(rgb.clip(0, 1), -1, 0).astype(np.float32)
    return rgb, np.log(hit_depth).astype(np.float32)


class MetricCNN(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 5, stride=2, padding=2), nn.GroupNorm(4, width), nn.SiLU())
        self.detail = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(width, width, 3, stride=2, padding=1),
                                     nn.GroupNorm(4, width), nn.SiLU(),
                                     nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.SiLU(),
                                     nn.Conv2d(width, width, 3, padding=3, dilation=3), nn.SiLU())
        self.point = nn.Conv2d(width * 2, 1, 1)
        self.scale = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, width),
                                   nn.SiLU(), nn.Linear(width, 1))

    def forward(self, image):
        features = self.detail(self.stem(image))
        context = self.context(features)
        up = F.interpolate(context, size=features.shape[-2:], mode='bilinear', align_corners=False)
        region = self.point(torch.cat((features, up), dim=1))
        region = region - region.mean((-2, -1), keepdim=True)
        scale = self.scale(context)[:, :, None, None]
        return F.interpolate(region, size=image.shape[-2:], mode='bilinear', align_corners=False)[:, 0] + scale[:, 0] + 1.9


def batch(cell_ids, seeds, names=CELLS):
    return tuple(torch.from_numpy(np.stack(seq)) for seq in zip(
        *(render(int(seed), names[int(cell)]) for seed, cell in zip(seeds, cell_ids))))


def evaluate(model, episodes, detail=None):
    output = {}
    model.eval()
    with torch.inference_mode():
        for name, (images, truth) in episodes.items():
            error = torch.cat([model(x) - z for x, z in zip(images.split(16), truth.split(16))])
            raw = (error.clamp(-8, 8).expm1().abs()).mean(dim=(1, 2))
            aligned = (error - error.flatten(1).median(dim=1)[0][:, None, None]).clamp(-8, 8).expm1().abs()
            d1 = (error.abs() < np.log(1.25)).float()
            output[name] = dict(raw=float(raw.mean()), aligned=float(aligned.mean()),
                                worst_quartile=float(raw.topk(max(1,len(raw)//4))[0].mean()),
                                delta1=float(d1.mean()))
            if detail is not None:
                for i, values in enumerate(zip(raw, aligned.mean((1,2)), d1.mean((1,2)))):
                    detail(name, i, *map(float, values))
    model.train()
    return output


def warmup(seed, warm, width, deadline):
    torch.manual_seed(seed)
    model = MetricCNN(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    rng = np.random.default_rng(seed)
    for update in range(warm):
        if update % 35 == 0:
            check(deadline)
            guard_thermal()
        scenes = rng.integers(1_000, 2_000_000, size=12)
        images, truth = batch(np.zeros(len(scenes), dtype=int), scenes)
        optimizer.zero_grad(set_to_none=True)
        err = F.smooth_l1_loss(model(images), truth, beta=.08)
        err.backward()
        optimizer.step()
    return model.state_dict()


def train(arm, seed, initial, update_limit, width, probes, directory, deadline, log):
    model = MetricCNN(width)
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, update_limit, eta_min=.00015)
    rng = np.random.default_rng(seed + 81181)
    resume = directory / f'{seed}-{arm}.pt'
    start = 1
    probability = np.full(len(CELLS), 1 / len(CELLS))
    if resume.exists():
        checkpoint = torch.load(resume, weights_only=True, map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['schedule'])
        probability = np.array(checkpoint['probability'])
        rng.bit_generator.state = checkpoint['rng']
        start = checkpoint['step'] + 1
    for step in range(start, update_limit + 1):
        if step % 20 == 1:
            check(deadline)
            guard_thermal()
        if step % 30 == 1:
            hints = evaluate(model, probes)
            losses = np.array([hints[name]['raw'] for name in CELLS])
            if arm == 'failure_driven':
                norm = (losses - losses.mean()) / max(.045, losses.std())
                reweight = np.exp(np.clip(norm, -2., 2.) * .9)
                probability = .48 / len(CELLS) + .52 * reweight / reweight.sum()
            elif arm == 'fixed_stress':
                probability = np.array([1,1,1,3,3,1,1,1,2,3,1,1], dtype=float)
                probability /= probability.sum()
            log.write(__import__('json').dumps(dict(arm=arm, seed=seed, step=step, probe=hints,
                                                      probability=probability.tolist())) + '\n')
            log.flush()
        u = rng.random(12)
        ids = np.searchsorted(np.cumsum(probability), u).clip(0,len(CELLS)-1)
        seen = rng.integers(4_000_000, 500_000_000, size=12)
        images, truth = batch(ids, seen)
        optimizer.zero_grad(set_to_none=True)
        err = F.smooth_l1_loss(model(images), truth, beta=.08)
        err.backward()
        optimizer.step()
        scheduler.step()
        if step % 60 == 0 or step == update_limit:
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            schedule=scheduler.state_dict(), step=step, rng=rng.bit_generator.state,
                            probability=probability.tolist()), resume.with_suffix('.part'))
            resume.with_suffix('.part').replace(resume)
            print(f'H05 {seed} {arm} step={step}/{update_limit} fit={err.item():.4f}', flush=True)
    return model


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--warmup', type=int, default=120)
    parser.add_argument('--seconds', type=int, default=1200)
    parser.add_argument('--seeds', type=int, nargs='+', default=[44, 197])
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--confirmation', action='store_true')
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start + args.seconds
    source = sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    stage = 'H09' if args.confirmation else 'H05'
    directory = RUNS / f'{stage}-{source}-{args.steps}-{args.width}'
    directory.mkdir(exist_ok=True)
    if (directory/'done.json').is_file() and (directory/'per_render.csv').is_file():
        print(f'{stage} already complete', flush=True)
        return 0
    append_event(dict(stage=stage, status='started', source=source, epoch_s=time.time()))
    probe = {n: batch([i] * 12, np.arange(520_000_000 + i * 2000, 520_000_012 + i * 2000), CELLS)
             for i, n in enumerate(CELLS)}
    outer = 720_000_000 if args.confirmation else 600_000_000
    test = {n: batch([i] * 48, np.arange(outer + i * 2000, outer + 48 + i * 2000), HOLDOUT)
            for i, n in enumerate(HOLDOUT)}
    if args.confirmation:
        from .curved import curved
        for i, name in enumerate(('ordinary', 'wide_deep', 'extreme_fov', 'deep_relayout')):
            views = [curved(outer + 200_000 + i * 1000 + j, name) for j in range(48)]
            test['curved_' + name] = tuple(torch.from_numpy(np.stack(t)) for t in zip(*views))
    fields = ['seed','arm','cell','raw','aligned','worst_quartile','delta1']
    with (directory / 'probe.jsonl').open('a') as log, (directory / 'per_cell.csv').open('w', newline='') as stream, (directory / 'per_render.csv').open('w', newline='') as image:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        picture = csv.DictWriter(image,fieldnames=('seed','arm','cell','scene','raw','aligned','delta1'))
        picture.writeheader()
        for seed in args.seeds:
            warm = directory / f'initial-{seed}.pt'
            if not warm.exists():
                torch.save(warmup(seed, args.warmup, args.width, deadline), warm.with_suffix('.part'))
                warm.with_suffix('.part').replace(warm)
            initial = torch.load(warm, weights_only=True, map_location='cpu')
            first = MetricCNN(args.width)
            first.load_state_dict(initial)
            for arm in ('warmup', 'uniform', 'fixed_stress', 'failure_driven'):
                model = first if arm == 'warmup' else train(arm, seed, initial, args.steps, args.width, probe,
                                                            directory, deadline, log)
                def detail(cell, scene, raw, aligned, delta1):
                    picture.writerow(dict(seed=seed,arm=arm,cell=cell,scene=scene,raw=raw,aligned=aligned,delta1=delta1))
                for cell, stats in evaluate(model, test, detail).items():
                    writer.writerow(dict(seed=seed, arm=arm, cell=cell, **stats))
                stream.flush()
                image.flush()
    event = dict(stage=stage,status='completed',epoch_s=time.time(),source=source,
                 wall_s=time.monotonic()-start,params=sum(p.numel() for p in model.parameters()),
                 steps=args.steps,warmup=args.warmup,seeds=args.seeds,train_cells=CELLS,held_cells=list(test),
                 bytes_downloaded=0,mode='synthetic RGB-only, optical axis metres', command=list(argv))
    save(directory / 'done.json', event)
    append_event(event)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
