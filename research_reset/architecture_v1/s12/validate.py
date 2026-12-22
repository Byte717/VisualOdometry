"""Check the complete training corpus and register measured coverage before fit."""

from collections import defaultdict
import json

import cv2
import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.models.moge_adapter import token_grid
from research_reset.prep.net import sha256_file
from .data import ARMS, SOURCE_LABELS, Corpus, read_rows, slot
from .probe import HERE, SCRATCH, save, scratch_headroom
from .stream import TRANSFER_LIMIT
from .train import STEPS, schedule


def usage():
    ledgers = {path.parent.name: json.loads(path.read_text())['bytes']
               for path in SCRATCH.glob('*/download_state.json')}
    used = scratch_headroom()
    if sum(ledgers.values()) > TRANSFER_LIMIT:
        raise RuntimeError('Session 12 reported transfer usage exceeds the approved limit')
    return dict(transfer_bytes=sum(ledgers.values()), per_root_transfer_bytes=ledgers, scratch_bytes=used)


def inspect_sample(row, path):
    if sha256_file(path) != row['staged_sha256']:
        raise ValueError(f'Prepared file hash mismatch: {path}')
    with np.load(path, allow_pickle=False) as arrays:
        rgb, z, k = (arrays[name] for name in ('rgb', 'z', 'intrinsics'))
    if (rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != np.uint8 or z.ndim != 2
            or z.dtype != np.float32 or k.shape != (3, 3) or not np.isfinite(k).all()
            or not np.allclose(k[2], [0, 0, 1]) or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[[0, 1], [1, 0]], 0) or np.isneginf(z).any()):
        raise ValueError(f'Invalid calibrated RGB/depth encoding: {path}')
    finite = np.isfinite(z)
    if int(finite.sum()) < 256 or (z[finite] <= 0).any():
        raise ValueError(f'Too few finite measurements or nonpositive axial depths: {path}')
    kxy = k[[0, 1], [0, 1]]
    s = z[finite].astype(np.float64)
    q05, q50, q95 = np.quantile(s, [.05, .5, .95]).tolist()
    fov_x, fov_y = np.degrees(2. * np.arctan(.5 / kxy)).tolist()
    # Older replay files use +inf for unknown. Only TartanAir has measured
    # semantic sky, explicitly preserved in the S12 preparation.
    sky = int(np.isposinf(z).sum()) if row['dataset'] == 'TartanAir' else 0
    return dict(id=row['id'], group=row['scene'], stream=row['stream'], family=row['dataset'],
                role=row['role'], label=SOURCE_LABELS[row['dataset']], sha256=row['staged_sha256'],
                finite_pixels=len(s), sky_pixels=sky, unknown_pixels=z.size-len(s)-sky, total_pixels=z.size,
                q05_m=q05, q50_m=q50, q95_m=q95, min_m=float(s.min()), max_m=float(s.max()),
                fov_x_deg=fov_x, fov_y_deg=fov_y, cx=float(k[0, 2]), cy=float(k[1, 2]))


def validate_arm(arm, workspace, coverage):
    corpus = Corpus(workspace, 11117, arm)
    active = defaultdict(list)
    examples = set()
    for step in range(1, STEPS + 1):
        source, index, view = slot(step - 1, arm)
        if (source, view) in examples:
            continue
        sid, got_view, batch = corpus.sample(step, 0, 1, 'real')
        height, width = batch['image'].shape[-2:]
        support = batch['depth_mask_fin']
        if (got_view != view or (height, width) != batch['depth'].shape[-2:]
                or token_grid(1200, height, width) != (30, 40)
                or token_grid(1728, height, width) != (36, 48) or int(support.sum()) < 256
                or not torch.isfinite(batch['image']).all() or not torch.isfinite(batch['intrinsics']).all()
                or (batch['depth'][support] <= 0).any()):
            raise ValueError(f'Unusable representative batch: {arm}/{source}/{sid}/{view}')
        active[source].append(dict(id=sid, update=step, source_draw=index, view=view, pixels=int(support.sum())))
        examples.add((source, view))
    streams = {}
    for stream, groups in corpus.groups.items():
        frames = [coverage[sid] for members in groups.values() for sid in members]
        distributions = {key: [min(r[key] for r in frames), max(r[key] for r in frames)]
                         for key in ('q05_m', 'q50_m', 'q95_m', 'fov_x_deg', 'fov_y_deg')}
        streams[stream] = dict(groups=len(groups), frames=len(frames), ranges=distributions,
                               finite_pixels=sum(r['finite_pixels'] for r in frames),
                               total_pixels=sum(r['total_pixels'] for r in frames))
    return dict(streams=streams, representative_batches=dict(active), fallbacks=corpus.fallbacks,
                schedule=schedule(arm))


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    out = SCRATCH / 'validation'
    out.mkdir(exist_ok=True)
    seen = {}
    results = {}
    for arm in ARMS:
        for row, directory in read_rows(arm):
            sid = row['id']
            path = directory / f'{sid}.npz'
            if sid not in seen:
                seen[sid] = inspect_sample(row, path)
            elif seen[sid]['sha256'] != row['staged_sha256']:
                raise ValueError(f'Conflicting arms for the same sample ID: {sid}')
        results[arm] = validate_arm(arm, out, seen)
        print(json.dumps(dict(arm=arm, streams=results[arm]['streams'])), flush=True)
    write_csv(out / 'per_frame.csv', list(seen.values()))
    result = dict(code_identity=code_identity(), usage=usage(), arms=results,
                  coverage_sha256=sha256_file(out / 'per_frame.csv'), validated_samples=len(seen))
    save(out / 'validation.json', result)
    save(HERE / 'training_coverage.json', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
