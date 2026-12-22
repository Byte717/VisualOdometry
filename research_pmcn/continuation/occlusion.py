"""H04: visibility supervision from calibrated virtual translations."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from research_pmcn import data
from research_pmcn.geometry import resize_camera
from .geometry import positive
from .run import HERE, RUNS, append_event, check, input_records, quality, save

H, W = 20, 28
SHIFTS = (-.27, -.075, .075, .27)
EPOCHS = 18
SEEDS = (131, 227, 559)
ARMS = ('direct', 'occlusion', 'shuffled')
LABEL_WIDTH = 384


def occluded(depth, focal, displacement):
    """Z-buffer support from the observed surface under camera x-translation."""
    y, x = np.nonzero(positive(depth))
    z = depth[y, x]
    col = np.rint(x - focal * displacement / z).astype(int)
    visible_projection = (col >= 0) & (col < depth.shape[1])
    y, x, col, z = (a[visible_projection] for a in (y, x, col, z))
    buffer = np.full(depth.shape, np.inf, dtype=np.float32)
    np.minimum.at(buffer, (y, col), z)
    support = np.zeros(depth.shape, dtype=np.float32)
    value = np.zeros_like(support)
    support[y, x] = 1.
    value[y, x] = z > (buffer[y, col] * 1.04 + .02)
    return value, support


def area(array):
    return cv2.resize(array.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


def model_input(rgb, a, b):
    loga = np.log(np.maximum(a, .02))
    logb = np.log(np.maximum(b, .02))
    ma = np.median(loga[positive(a)])
    mb = np.median(logb[positive(b)])
    la, lb = area(loga - ma), area(logb - mb)
    color = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1.
    gradx = cv2.Sobel(la, cv2.CV_32F, 1, 0) / 2
    grady = cv2.Sobel(la, cv2.CV_32F, 0, 1) / 2
    return np.moveaxis(np.dstack([color, la, lb - la, np.abs(lb - la), gradx, grady]), -1, 0)


def region_labels(z, camera):
    h, w = z.shape
    nh = max(H, round(h * LABEL_WIDTH / w))
    zz = cv2.resize(z, (LABEL_WIDTH, nh), interpolation=cv2.INTER_NEAREST_EXACT)
    K = resize_camera(camera, (LABEL_WIDTH / w, nh / h))
    obs, weights = [], []
    for shift in SHIFTS:
        vis, valid = occluded(zz, K[0, 0], shift)
        support = area(valid)
        obs.append(area(vis) / np.maximum(1e-6, support))
        weights.append((support >= .03).astype(np.float32) * np.minimum(1., support * 5))
    return np.stack(obs), np.stack(weights)


def dense_target(shape, pick, gt, pred):
    y, x = np.unravel_index(pick, shape)
    bin_id = ((y + .5) * H / shape[0]).astype(int) * W + ((x + .5) * W / shape[1]).astype(int)
    log_res = np.log(gt) - np.log(pred)
    log_res -= np.median(log_res)
    count = np.bincount(bin_id, minlength=H * W)
    target = np.bincount(bin_id, weights=log_res, minlength=H * W) / np.maximum(1, count)
    ids = np.array([y, x])
    soft = np.minimum(count / 5., 1.).reshape(H, W)
    return target.reshape(H, W).astype(np.float32), soft.astype(np.float32), ids


def prepare(rows, directory, deadline):
    cohort = data.V5Cohort()
    cache = directory / 'cache'
    cache.mkdir(exist_ok=True)
    records = []
    for i, row in enumerate(rows):
        if i % 8 == 0:
            check(deadline)
        path = cache / f'{row.sample_id}.npz'
        if not path.is_file():
            rgb, K, a, b, gt, pick, x, y, p, n, input_count = input_records(row, cohort)
            # The test labels are read out for metrics only and are not passed
            # to the decoder. Pixel support never enters the model tensor.
            if row.origin == 'v5':
                z = cohort.load(row.domain, row.index).depth
            else:
                with np.load(data.S9 / 'fresh' / f'{row.sample_id}.npz', allow_pickle=False) as obj:
                    z = obj['gt']
            target, target_mask, _ = dense_target(z.shape, pick, gt, p)
            visibility, mask = region_labels(z, K)
            context = model_input(rgb, a, b)
            record = dict(x=context, target=target, weight=target_mask, v=visibility, vw=mask,
                          p=p, gt=gt, u=(x + .5) * W / z.shape[1] - .5,
                          y=(y + .5) * H / z.shape[0] - .5, input_count=input_count)
            if not all(np.isfinite(v).all() for v in record.values()):
                raise ArithmeticError(f'Nonfinite visibility records: {row.sample_id}')
            with path.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream, **record)
            path.with_suffix('.part').replace(path)
        with np.load(path, allow_pickle=False) as obj:
            records.append({k: obj[k] for k in obj.files})
        if (i + 1) % 32 == 0:
            print(f'H04 visibility cache {i+1}/{len(rows)}', flush=True)
    return records


class VisibilityDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=2, dilation=2), nn.SiLU())
        self.readout = nn.Conv2d(16, 5, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, rgb_shape):
        field = self.readout(self.encoder(rgb_shape))
        residual = .5 * field[:, 0].tanh()
        residual = residual - residual.mean(dim=(-1, -2), keepdim=True)
        return residual, field[:, 1:]


def occlusion_score(logits, truth, mask):
    loss = F.binary_cross_entropy_with_logits(logits, truth, reduction='none')
    return ((loss * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp(min=1))


def shuffle_within_depth(labels, mask, relative, rng):
    # Preserve per-image channel class frequencies and approximate local
    # depth association while removing the pixel-specific visibility target.
    result = labels.copy()
    for i, depth in enumerate(relative):
        bins = np.digitize(depth.ravel(), np.quantile(depth, [.2, .4, .6, .8]))
        for c in range(mask.shape[1]):
            value = result[i, c].ravel()
            for bucket in range(5):
                active = np.flatnonzero((bins == bucket) & (mask[i, c].ravel() > 0))
                value[active] = value[rng.permutation(active)]
    return result


def sample_frames(rows, train, rng):
    # Cycle through sources, sample a scene uniformly within the source, then
    # select one image. Groups with more frames do not get extra exposures.
    groups = defaultdict(lambda: defaultdict(list))
    for i in train:
        groups[rows[i].family][rows[i].group].append(i)
    blocks = []
    families = sorted(groups)
    for _ in range(int(np.ceil(len(train) / 8))):
        batch = []
        for fam in rng.permutation(families * int(np.ceil(8 / len(families))))[:8]:
            group = rng.choice(sorted(groups[fam]))
            batch.append(rng.choice(groups[fam][group]))
        blocks.append(np.asarray(batch, dtype=int))
    return blocks


def train_one(arm, seed, split, rows, records, ts, train, tests, curve, checkpoint, deadline):
    if checkpoint.exists():
        snapshot = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model = VisibilityDecoder()
        model.load_state_dict(snapshot['weights'])
        for row in snapshot['curve']:
            curve.writerow(row)
        return model
    check(deadline)
    torch.manual_seed(seed)
    model = VisibilityDecoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00025)
    rng = np.random.default_rng(seed)
    if arm == 'shuffled':
        permuted = shuffle_within_depth(ts['v'][train].numpy(), ts['vw'][train].numpy(),
                                        ts['x'][train, 3].numpy(), np.random.default_rng(77))
        v = ts['v'].clone()
        v[train] = torch.from_numpy(permuted)
    else:
        v = ts['v']
    saved_curves = []
    for epoch in range(1, EPOCHS + 1):
        for ix in sample_frames(rows, train, rng):
            optimizer.zero_grad(set_to_none=True)
            correct, logits = model(ts['x'][ix])
            residual = F.smooth_l1_loss(correct, ts['target'][ix], reduction='none', beta=.04)
            supervised = (residual * ts['weight'][ix]).sum((1, 2)) / ts['weight'][ix].sum((1, 2)).clamp(min=1)
            auxiliary = occlusion_score(logits, v[ix], ts['vw'][ix])
            loss = supervised.mean() + (.10 * auxiliary.mean() if arm != 'direct' else 0.)
            loss.backward()
            optimizer.step()
        lr.step()
        if epoch in (1, 3, 6, 12, EPOCHS):
            with torch.no_grad():
                for part, indices in (('fit', train), ('held', tests)):
                    prediction, logits = model(ts['x'][indices])
                    er = ((prediction - ts['target'][indices]).abs() * ts['weight'][indices]).sum((1, 2))
                    er = er / ts['weight'][indices].sum((1, 2)).clamp(min=1)
                    oc = occlusion_score(logits, ts['v'][indices], ts['vw'][indices])
                    item = dict(split=split, arm=arm, seed=seed, epoch=epoch, part=part,
                                residual_mae=float(er.mean()), visibility_nll=float(oc.mean()))
                    saved_curves.append(item)
                    curve.writerow(item)
    temporary = checkpoint.with_suffix('.part')
    torch.save(dict(weights=model.state_dict(), optimizer=optimizer.state_dict(), curve=saved_curves,
                    epoch=EPOCHS, seed=seed), temporary)
    temporary.replace(checkpoint)
    return model


def run(deadline):
    import inspect
    from . import geometry
    from . import run as common
    source = sha256(Path(__file__).read_bytes() + inspect.getsource(geometry).encode()
                    + inspect.getsource(common).encode()).hexdigest()[:16]
    directory = RUNS / f'H04-{source}'
    directory.mkdir(exist_ok=True)
    start = time.monotonic()
    append_event(dict(stage='H04', status='started', source=source, epoch_s=time.time()))
    rows = data.index()
    records = prepare(rows, directory, deadline)
    ts = {k: torch.from_numpy(np.stack([r[k] for r in records])) for k in ('x','target','weight','v','vw')}
    fields = ('split', 'arm', 'id', 'family', 'domain', 'group', 'n', 'input_count', 'raw_absrel',
              'aligned_absrel', 'delta1', 'log_bias', 'seed', 'visibility_nll')
    with (directory / 'per_frame.csv').open('w', newline='') as stream, (directory / 'curves.csv').open('w', newline='') as curves:
        output = csv.DictWriter(stream, fieldnames=fields)
        output.writeheader()
        curve = csv.DictWriter(curves, fieldnames=['split','arm','seed','epoch','part','residual_mae','visibility_nll'])
        curve.writeheader()
        for split, train, indices in data.real_folds(rows):
            print(f'H04 {split} train={len(train)} held={len(indices)}', flush=True)
            for seed in SEEDS:
                for arm in ('baseline',) + ARMS:
                    if arm != 'baseline':
                        checkpoint = directory / f'{split}-{seed}-{arm}.pt'
                        model = train_one(arm, seed, split, rows, records, ts, train, indices, curve,
                                          checkpoint, deadline)
                        with torch.inference_mode():
                            field, logits = model(ts['x'][indices])
                            nll = occlusion_score(logits, ts['v'][indices], ts['vw'][indices]).numpy()
                        field = field.numpy()
                    for j, i in enumerate(indices):
                        row, r = rows[i], records[i]
                        dx = 0. if arm == 'baseline' else cv2.remap(
                            field[j], r['u'].astype(np.float32)[:, None], r['y'].astype(np.float32)[:, None],
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
                        raw, aligned, delta, bias = quality(r['gt'], r['p'], dx)
                        output.writerow(dict(split=split, arm=arm, id=row.sample_id, family=row.family, domain=row.domain,
                                             group=row.group, n=len(r['p']), input_count=int(r['input_count']), seed=seed,
                                             raw_absrel=raw, aligned_absrel=aligned, delta1=delta, log_bias=bias,
                                             visibility_nll=float(nll[j]) if arm != 'baseline' else ''))
                    stream.flush()
                    curves.flush()
    event = dict(stage='H04', status='completed', source=source, wall_s=time.monotonic()-start,
                 frames=len(rows), downloads_bytes=0, epoch_s=time.time(), device='cpu',
                 fitted_parameters=sum(p.numel() for p in model.parameters()), epochs=EPOCHS,
                 seeds=SEEDS, shifts_m=SHIFTS, baseline_sha=data.BASE_SHA)
    save(directory / 'done.json', event)
    append_event(event)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=520)
    options = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(time.monotonic() + options.seconds)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
