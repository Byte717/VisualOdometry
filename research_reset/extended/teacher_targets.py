"""E016: test sparse training-target corrections against withheld dense labels."""

import argparse
import hashlib
from itertools import chain
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, cg

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .edge_transport import divergence
from .reconstruct import adjacent, positive
from .replay import dev_cases, external_cases, score_case, summarize
from .transport_screen import common_grid


HERE = Path(__file__).resolve().parent
MASKS = ('random25', 'scanline6')
SEED = 11117


def anchor_mask(valid, key, mode):
    seed = int.from_bytes(hashlib.sha256(f'{SEED}:{key}'.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    if mode == 'scanline6':
        phase = rng.integers(16)
        return valid & ((np.arange(valid.shape[0])[:, None] % 16) == phase)
    anchors = np.flatnonzero(valid)
    chosen = rng.choice(anchors, size=len(anchors) // 4, replace=False)
    result = np.zeros(valid.shape, dtype=bool)
    result.flat[chosen] = True
    return result


def impute(log_teacher, support, observed, residual, guided):
    """Solve a screened, weighted graph regression on model support."""
    ((dx, valid_x), (dy, valid_y)) = adjacent(log_teacher, support)
    if guided:
        wx = valid_x * np.maximum(.02, np.exp(-(dx / .10)**2))
        wy = valid_y * np.maximum(.02, np.exp(-(dy / .10)**2))
    else:
        wx, wy = valid_x, valid_y
    diagonal = np.float32(.02) + observed
    right = np.zeros_like(log_teacher, dtype=np.float32)
    right[observed] = residual

    def apply(vector):
        x = vector.reshape(log_teacher.shape)
        links = divergence(np.diff(x, axis=1) * wx, np.diff(x, axis=0) * wy)
        return (links + diagonal * x).ravel()

    matrix = LinearOperator((right.size, right.size), matvec=apply, dtype=right.dtype)
    solution, status = cg(matrix, right.ravel(), maxiter=180, rtol=2e-5)
    if status != 0:
        raise ArithmeticError(f'Teacher target interpolation failed to converge: {status}')
    return solution.reshape(right.shape)


def interpolate_bracket(observed, residual, blocked_links):
    """Interpolate an affine residual on each eligible column segment."""
    height, width = observed.shape
    row = np.arange(height)[:, None]
    col = np.arange(width)
    above = np.maximum.accumulate(np.where(observed, row, -1), axis=0)
    below = np.minimum.accumulate(np.where(observed, row, height)[::-1], axis=0)[::-1]
    first, last = above.clip(0, height-1), below.clip(0, height-1)
    gaps = np.pad(np.cumsum(blocked_links, axis=0, dtype=np.int32), ((1, 0), (0, 0)))
    covered = (above >= 0) & (below < height) & (below - above <= 32) & (gaps[first, col] == gaps[last, col])
    values = np.zeros(observed.shape, dtype=np.float32)
    values[observed] = residual
    weight = (row - first) / (last - first).clip(min=1)
    correction = values[first, col] + weight * (values[last, col] - values[first, col])
    return np.where(covered, correction, 0.).astype(np.float32), covered


def targets(teacher, support, observed, labels, bracket=False):
    log_teacher = np.log(np.where(support, teacher, 1.))
    errors = np.log(labels[observed]) - log_teacher[observed]
    gauge = float(np.median(errors))
    residual = (errors - gauge).clip(-.25, .25)
    result = {}
    for arm, guided in (('scalar', None), ('isotropic', False), ('guided', True)):
        local = 0. if guided is None else impute(log_teacher, support, observed, residual, guided)
        result[arm] = np.where(support, teacher * np.exp(gauge + local), 0)
    bracket_support = {}
    if bracket:
        _, (dy, valid) = adjacent(log_teacher, support)
        for arm, block in (('bracket', ~valid), ('bracket_guided', ~valid | (abs(dy) > .10))):
            correction, bracket_support[arm] = interpolate_bracket(observed, residual, block)
            result[arm] = np.where(support, teacher * np.exp(gauge + correction), 0)
    return result, dict(log_gauge=gauge, clipped_anchors=int((abs(errors-gauge) > .25).sum())), bracket_support


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--study', choices=('E016', 'E017'), default='E016')
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / args.study
    if (out / 'done.json').exists():
        raise FileExistsError(f'{args.study} is already complete')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    compat.install()
    start = time.monotonic()
    bracket = args.study == 'E017'
    masks = ('scanline6',) if bracket else MASKS
    sources, metrics, bracket_rows = {}, {mask: [] for mask in masks}, []
    for case, gt, camera, models in chain(dev_cases(sources, False), external_cases(sources)):
        if case['family'] not in ('ARKitScenes', 'middlebury2021'):
            continue
        if time.monotonic() - start > 180:
            raise TimeoutError(f'{args.study} exceeded the CPU diagnostic ceiling')
        student = 'R158'
        if case['family'] == 'middlebury2021':
            gt, models = common_grid(gt, models, dense=True)
            student = 'R50L11'
        teacher = models['initial']
        support = positive(teacher) & positive(models[student])
        valid = positive(gt) & support
        scene_result = {mask: [] for mask in masks}
        for mask in masks:
            used = anchor_mask(valid, case['id'], mask)
            if used.sum() < 10:
                raise ValueError(f'Insufficient observed labels on {case["id"]} {mask}')
            withheld = np.where(valid & ~used, gt, 0.)
            estimates, attributes, brackets = targets(teacher, support, used, gt, bracket=bracket)
            estimates = dict(models, **estimates)
            if bracket:
                for name, inside in brackets.items():
                    attributes[f'{name}_withheld_pixels'] = int((inside & valid & ~used).sum())
                limited = np.where(brackets['bracket_guided'], withheld, 0.)
                if np.count_nonzero(limited) < 10:
                    raise ValueError(f'Insufficient guided bracket support on {case["id"]}')
                diagnostic = list(score_case(case, limited, camera, estimates, treated=None))
                scene_result['guided_bracket_subset'] = diagnostic
                bracket_rows.extend(diagnostic)
            rows = score_case(case, withheld, camera, estimates, treated=None)
            for row in rows:
                if row['pixels'] != int((valid & ~used).sum()):
                    raise ValueError('Paired score support changed after imputation')
                row.update(sparse_mask=mask, observed=int(used.sum()), original_eligible=int(valid.sum()),
                           protocol='partial_training_target_diagnostic', **attributes)
                scene_result[mask].append(row)
                metrics[mask].append(row)
        save(out / f'scene_{case["id"]}.json', scene_result)
    rows, summary, changes = [], [], []
    for mask, observations in metrics.items():
        if len(observations) != (77 if bracket else 55):
            raise ValueError(f'Incomplete {args.study} evaluation panel: {mask}')
        references = ('scalar', 'isotropic', 'guided', 'bracket') if bracket else ('scalar', 'isotropic')
        aggregate, paired = summarize(observations, args.study, extra_references=references)
        rows.extend(observations)
        summary.extend(dict(r, sparse_mask=mask) for r in aggregate)
        changes.extend(dict(r, sparse_mask=mask) for r in paired)
    for name, records in (('per_scene', rows), ('summary', summary), ('paired_changes', changes)):
        write_csv(out / f'{name}.csv', records)
    if bracket:
        write_csv(out / 'bracket_subset.csv', bracket_rows)
    save(out / 'done.json', dict(status='complete', source_sha256=sha256_file(args.snapshot),
                                 protocol_sha256=sha256_file(out / 'protocol.md'), code_identity=code_identity(),
                                 inputs=sources, device='cpu', seed=SEED, masks=masks, rows=len(rows),
                                 seconds=time.monotonic() - start))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
