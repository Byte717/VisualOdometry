"""E005: fixed support-aware log-ratio gradient controls on analytic labels."""

import json
from pathlib import Path
import time

import torch
from torch.nn.functional import smooth_l1_loss

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .gradient_audit import synthetic_cases


HERE = Path(__file__).resolve().parent


def delta(x, radius, axis):
    return x.narrow(axis, radius, x.size(axis) - radius) - x.narrow(axis, 0, x.size(axis) - radius)


def gradients(points, depth, kind):
    prediction = points.detach().clone().requires_grad_(True)
    target_valid = torch.isfinite(depth)
    target = torch.where(target_valid, depth, 1.).log()
    gradient, counts, radii = [], [], []
    for axis in (1, 2):
        radius = 1
        pair = target_valid.narrow(axis, radius, target.size(axis) - radius)
        pair = pair & target_valid.narrow(axis, 0, target.size(axis) - radius)
        if kind == 'axis_fallback' and not pair.any():
            radius = 4
            pair = target_valid.narrow(axis, radius, target.size(axis) - radius)
            pair = pair & target_valid.narrow(axis, 0, target.size(axis) - radius)
        error = (delta(prediction, radius, axis) - delta(target, radius, axis)) / radius
        loss = smooth_l1_loss(error, torch.zeros_like(error), beta=.03, reduction='none')
        denominator = pair.numel() if kind == 'raster_adjacent' else max(int(pair.sum()), 1)
        (g,) = torch.autograd.grad((loss * pair).sum() / (2 * denominator), prediction)
        gradient.append(g)
        counts.append(int(pair.sum()))
        radii.append(radius)
    return gradient, counts, radii


def similarity(a, b):
    x, y = a.flatten().double(), b.flatten().double()
    nx, ny = float(torch.linalg.vector_norm(x)), float(torch.linalg.vector_norm(y))
    return float(torch.dot(x, y)) / (nx * ny) if nx and ny else None


def main(argc: int, *argv: str) -> int:
    out = HERE / 'experiments' / 'E005'
    if (out / 'done.json').exists():
        raise FileExistsError('E005 is already complete')
    torch.set_num_threads(1)
    compat.install()
    start = time.monotonic()
    reference, records = {}, []
    for meta, batch, output in synthetic_cases():
        if meta['scenario'] == 'scan_C':
            continue
        log_prediction = output['points'][..., 2].detach().log()
        depth = batch['depth']
        if meta['scenario'] == 'full_B':
            reference[meta['id']] = gradients(log_prediction, depth, 'axis_adjacent')[0]
        clean = reference[meta['id']]
        for kind in ('raster_adjacent', 'axis_adjacent', 'axis_fallback'):
            g, count, radii = gradients(log_prediction, depth, kind)
            records.append(dict(meta, kind=kind, y_pairs=count[0], x_pairs=count[1], radii=radii,
                                vertical_norm=float(torch.linalg.vector_norm(g[0])),
                                horizontal_norm=float(torch.linalg.vector_norm(g[1])),
                                cosine_clean=similarity(g[0]+g[1], clean[0]+clean[1]),
                                cosine_y=similarity(g[0], clean[0]), cosine_x=similarity(g[1], clean[1])))
    if len(records) != 48:
        raise ValueError('Incomplete scene/condition/control matrix')
    result = out / 'samples.jsonl'
    part = result.with_suffix('.part')
    part.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in records))
    part.replace(result)
    save(out / 'done.json', dict(status='complete', device='cpu', torch=str(torch.__version__),
                                 code_identity=code_identity(), script_sha256=sha256_file(Path(__file__)),
                                 source_inputs=sha256_file(HERE / 'gradient_audit.py'), rows=len(records),
                                 seconds=time.monotonic() - start, trace_sha256=sha256_file(result)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
