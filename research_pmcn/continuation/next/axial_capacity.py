"""H56: quantify the room for a focal-guided axial correction after scale alignment."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..confirm_camera import resources
from ..run import RUNS, append_event, quality, save
from .offaxis import grids, ray_uv
from .registered_mediation import tensor
from .resolution_mediation import cases, load
from .rotation_replay import split_depth
from .virtual_camera import fov, model_cpu, norm_focal, recover, resize, samples

TOKENS = 576
FLOOR = .01
LIMIT = .45
SCALE_BOUNDS = (float(np.exp(-LIMIT)), float(np.exp(LIMIT)))
GRID = tuple(np.linspace(-LIMIT, LIMIT, 13).tolist())
METRICS = ('raw_absrel', 'aligned_absrel', 'delta1', 'log_bias')


def coefficient(points, directions, weights):
    """Compute the slope of the fixed-support least-squares shift versus focal ratio."""
    normal = np.sum(weights * np.sum(directions**2, axis=-1))
    if normal <= 1e-10:
        return 0.
    return float(np.sum(weights * np.sum(directions * points[:, :2], axis=-1))/normal)


def constrained_l1(origin, slope, truth, bounds, neutral):
    """Exact one-parameter clipped AbsRel minimizer by integrating its piecewise slope."""
    lo, hi = bounds
    variable = slope > 0
    origin, slope, truth = origin[variable], slope[variable], truth[variable]
    breaks = np.concatenate(((FLOOR-origin)/slope, (truth-origin)/slope))
    weight = slope/truth
    jumps = np.concatenate((-weight, 2*weight))
    order = np.argsort(breaks)
    breaks = breaks[order]
    derivative = np.r_[0., np.cumsum(jumps[order], dtype=np.float64)]
    interior = breaks[(breaks > lo) & (breaks < hi)]
    nodes = np.unique(np.r_[lo, interior, np.clip(neutral, lo, hi), hi])
    left_slope = derivative[np.searchsorted(breaks, nodes[:-1], side='right')]
    steps = np.r_[0., np.cumsum(left_slope*np.diff(nodes), dtype=np.float64)]
    minima = np.flatnonzero(steps <= steps.min()+1e-9)
    return float(nodes[minima[np.argmin(np.abs(nodes[minima]-neutral))]])


@torch.inference_mode()
def forecasts(model, rgb, known_f):
    image = tensor(resize(rgb))
    raw = ma.decode(model, ma.encode(model, image, TOKENS))
    stock = ma.recover_depth(raw['points'], raw['mask'], raw['log_scale'])
    base = stock['depth'][0].numpy()
    h, w = base.shape
    focal = norm_focal(float(stock['focal'][0]), h, w)
    if not np.isfinite(focal) or focal <= 0:
        raise FloatingPointError('Native focal is unavailable')
    support = grids(raw['points'][0].numpy(), raw['mask'][0].numpy() > .5)
    radial = 0.
    if support is not None:
        points, uv, _ = support
        direction = ray_uv(uv, np.array([focal, focal*w/h, .5, .5]))
        shifted = points[:, 2] + float(stock['shift'][0])
        residual = np.linalg.norm(points[:, :2] - direction*shifted[:, None], axis=1)
        width = max(.0001, .04*float(np.median(np.linalg.norm(points, axis=1))))
        weights = 1/np.sqrt(1+(residual/width)**2)
        radial = max(0., coefficient(points, direction, weights)*float(raw['log_scale'][0].exp()))
    known = recover(raw, fov(known_f))[0]
    gauge, shape = split_depth(base)
    known_gauge = split_depth(known)[0]
    oracle_bounds = tuple(radial*np.expm1(d) for d in (-LIMIT, LIMIT))
    fixed_response = radial*np.expm1(np.clip(np.log(known_f/focal), -LIMIT, LIMIT))
    return dict(baseline=base, supplied_focal=known, supplied_metric=np.exp(known_gauge+shape),
                supplied_anchored=base+fixed_response), radial, oracle_bounds, focal, gauge


def oracles(native, gt, radial, shift_bounds):
    scale = constrained_l1(np.zeros_like(native), native, gt, SCALE_BOUNDS, 1.)
    shift = constrained_l1(native, np.ones_like(native), gt, shift_bounds, 0.)
    joint = []
    for b in (shift, *(radial*np.expm1(grid) for grid in GRID)):
        altered = np.maximum(FLOOR, native+b)
        a = constrained_l1(np.zeros_like(native), altered, gt, SCALE_BOUNDS, 1.)
        score = float(np.mean(np.abs(np.maximum(FLOOR, a*altered)-gt)/gt))
        joint.append((score, abs(b), b, a))
    _, _, b, a = min(joint)
    return dict(oracle_scale=(native*scale, scale, 0.), oracle_shift=(native+shift, 1., shift),
                oracle_joint=(np.maximum(FLOOR, native+b)*a, a, b))


def known_fx(row, cohort):
    if row['split'] == 'archive_development':
        path = Path(row['directory'])/f'{row["id"]}.npz'
        with np.load(path, allow_pickle=False) as file:
            return float(file['intrinsics'][0, 0])
    frame = cohort.load(row['domain'], row['index'])
    return float(frame.K[0, 0]/frame.rgb.shape[1])


def score(model, cohort, row):
    rgb, z = load(row, cohort)
    truth_f = known_fx(row, cohort)
    maps, radial, shift_bounds, native_f, gauge = forecasts(model, rgb, truth_f)
    yy, xx = np.where(np.isfinite(z) & (z >= .15) & (z <= 120.))
    if not len(yy):
        raise ValueError(f'No labelled pixels in {row["id"]}')
    if len(yy) > 12000:
        rng = np.random.default_rng(int(sha256(row['id'].encode()).hexdigest()[:8], 16))
        kept = rng.choice(len(yy), 12000, replace=False)
        yy, xx = yy[kept], xx[kept]
    gt = z[yy, xx].astype(np.float64)
    points = {arm: (samples(a.astype(np.float32), xx, yy, z.shape), 1., 0.) for arm, a in maps.items()}
    # Compare every diagnostic oracle on the same positive baseline representation.
    base = np.maximum(FLOOR, points['baseline'][0]).astype(np.float64)
    points.update(oracles(base, gt, radial, shift_bounds))
    identity = {key: row[key] for key in ('split', 'id', 'group', 'family')}
    result = []
    for arm, (d, scale, offset) in points.items():
        if not np.isfinite(d).all():
            raise FloatingPointError(f'Nonfinite {arm} on {row["id"]}')
        stats = quality(gt, np.maximum(FLOOR, d), 0.)
        result.append(dict(identity, arm=arm, n=len(gt), native_focal=native_f, supplied_focal=truth_f,
                           radial_m=radial, radial_over_gauge=radial/np.exp(gauge),
                           fitted_scale=scale, offset_m=offset, nonpositive=float((d<=0).mean()),
                           **dict(zip(METRICS, stats))))
    return result


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start + 2500
    files = ('axial_capacity.py', 'resolution_mediation.py', 'offaxis.py', 'virtual_camera.py')
    digests = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source = sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:16]
    out = RUNS / f'H56-{source}'
    cache = out / 'frames'
    cache.mkdir(parents=True, exist_ok=True)
    rows = cases()
    unfinished = [r for r in rows if not (cache / f'{r["id"]}.json').is_file()]
    if unfinished:
        resources(deadline, preflight=True)
        model, weight = model_cpu('b')
        cohort = data.V5Cohort()
        protocol = dict(source=source, files=digests, v5_code=code_identity(), weights=weight,
                        tokens=TOKENS, frames=rows, log_bounds=LIMIT, joint_grid=list(GRID),
                        rule='Use calibrated and target-optimized responses only as development diagnostics.')
        path = out / 'protocol.json'
        if path.is_file() and json.loads(path.read_text()) != protocol:
            raise ValueError('Frozen H56 protocol changed between frame batches')
        if not path.is_file():
            save(path, protocol)
        for row in unfinished[:9]:
            values = score(model, cohort, row)
            save(cache/f'{row["id"]}.json', values)
            print(f'H56 {row["id"]} shift plus scale raw={values[-1]["raw_absrel"]:.5f}', flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(unfinished)>9:
            return 75
    data_rows = [v for row in rows for v in json.loads((cache/f'{row["id"]}.json').read_text())]
    with (out/'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=data_rows[0].keys())
        writer.writeheader()
        writer.writerows(data_rows)
    complete = dict(stage='H56', status='completed', source=source, wall_s=time.monotonic()-start,
                    frames=len(rows), epoch_s=time.time(), command=list(argv))
    save(out/'done.json', complete)
    append_event(complete)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
