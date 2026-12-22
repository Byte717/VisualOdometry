"""Run the registered E009 paired transport screen from frozen prediction caches."""

import argparse
from itertools import chain
from pathlib import Path
import resource
import subprocess
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .edge_transport import sharpen, transfer
from .reconstruct import positive, reconstructions
from .replay import BOOTSTRAP_SEED, dev_cases, external_cases, score_case, summarize


HERE = Path(__file__).resolve().parent


def common_grid(gt, models, dense):
    h, w = gt.shape
    target_h, target_w = (round(288*size/min(h, w)) for size in (h, w))
    size = (target_w, target_h)
    if dense:
        labels = cv2.resize(gt, size, interpolation=cv2.INTER_NEAREST_EXACT)
    else:
        y, x = np.nonzero(positive(gt))
        ry, rx = ((y+.5)*target_h/h).astype(int), ((x+.5)*target_w/w).astype(int)
        labels = np.full((target_h, target_w), np.inf, dtype=np.float32)
        np.minimum.at(labels, (ry, rx), gt[y, x])
    depths = {}
    for name, p in models.items():
        valid = positive(p)
        mass = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        summed = cv2.resize(np.where(valid, p, 0.), size, interpolation=cv2.INTER_AREA)
        depths[name] = np.where(mass > .5, summed / np.maximum(mass, 1e-6), 0.)
    return labels, depths


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--study', choices=('E009', 'E010'), default='E009')
    args = parser.parse_args(argv[1:])
    snapshot = sha256_file(args.snapshot)
    out = HERE / 'experiments' / args.study
    if (out / 'done.json').exists():
        raise FileExistsError(f'{args.study} is already complete')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    compat.install()
    start = time.monotonic()
    sources, rows, diagnostics = {}, [], []
    for case, labels, camera, models in chain(dev_cases(sources, all_arms=False), external_cases(sources)):
        student = 'R158'
        grid = 'native_dev_grid'
        if case['role'] == 'project_exposed':
            student = 'R50L11'
            grid = 'short_side_288'
            labels, models = common_grid(labels, models, case['family'] == 'middlebury2021')
        case.update(grid=grid, student=student)
        original, adapted = models['initial'], models[student]
        intervention = transfer if args.study == 'E009' else sharpen
        variants, metrics = intervention(original, adapted)
        controls, _ = reconstructions(original, adapted)
        models.update(variants, gaussian=controls['gaussian'], global_gauge=controls['global'])
        diagnostics.append(dict(case, **metrics))
        for row in score_case(case, labels, camera, models, treated=None):
            if row.get('gt_edges'):
                matches = row['gt_edges'] * row['recall_at_0']
                row['edge_f1_at_0'] = 2 * matches / (row['gt_edges'] + row['pred_edges'])
            rows.append(row)
    if len(rows) != 120:
        raise ValueError(f'Incomplete paired reconstruction panel: {len(rows)} of 120 rows')
    control = 'amplitude' if args.study == 'E009' else 'self_sharpen'
    summary, changes = summarize(rows, args.study, extra_references=(control, 'gaussian', 'global_gauge'),
                                 extra_metrics=('edge_f1_at_0',))
    for name, records in (('per_scene', rows), ('summary', summary), ('paired_changes', changes),
                          ('transport', diagnostics)):
        write_csv(out / f'{name}.csv', records)
    save(out / 'done.json', dict(status='complete', device='cpu', source_sha256=snapshot,
                                 git_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                                 code_identity=code_identity(), inputs=sources, training_seeds=[11117],
                                 bootstrap_seed=BOOTSTRAP_SEED, rows=len(rows), seconds=time.monotonic() - start,
                                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(f'{args.study}: {len(rows)} rows and {len(diagnostics)} scene diagnostics', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
