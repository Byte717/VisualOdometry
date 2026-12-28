"""Standard benchmarks at native resolution, read straight from MoGe's evaluation archives (NYUv2, iBims-1, DIODE indoor).

One scorer for every model, released or ours.  A model is a function predict(image, K) -> depth:
    image (H, W, 3) uint8 RGB at the benchmark's own resolution, K (3, 3) pixels or None, depth (H, W) metres on the CPU.
Protocol 'U' passes K = None (the model estimates its camera): the main protocol.  'K' passes the true camera.
Scores are per image over pixels with 0.1 <= depth <= 20 m, then averaged over images (as the papers report) and over scenes.
    absrel, d1        raw metres
    absrel_si, d1_si  after one per-image median scale: shape only, a diagnostic
    size              |median ln(prediction / truth)|
DIODE: the archive says fx = 1321 px where DIODE documents 886.81; this repo has evidence for the latter, so read DIODE under U only.
These are the archives' crops and depth encoding, not each paper's own loader: compare models scored HERE with each other,
never with a number printed in a paper.
"""
from __future__ import annotations

import collections
import io
import json
import zipfile
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
SCRATCH = REPO / 'DepthModelMax_Research/.scratch/depthpro75_20261227'
ARCHIVES = {'nyu': 'NYUv2', 'ibims': 'iBims-1', 'diode_in': 'DIODE'}
NYU_SCENES = REPO / 'DepthModelMax_Research/campaigns/jepa_mac_20261227/manifests/nyu_scenes.json'
MIN_DEPTH, MAX_DEPTH = 0.1, 20.0
METRICS = ('absrel', 'd1', 'absrel_si', 'd1_si', 'size')


def pick_device(name: Optional[str] = None):
    """The named device, else an NVIDIA chip, else the Mac's, else the processor."""
    import torch
    if name:
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


def decode_log_depth(data: bytes) -> np.ndarray:
    """moge/utils/io.py read_depth: 0 unknown, 65535 infinite, else log scale between the PNG text fields near and far."""
    im = Image.open(io.BytesIO(data))
    near, far = float(im.info['near']), float(im.info['far'])
    q = np.array(im)
    x = (q.astype(np.float64) - 1) / 65533
    d = near ** (1 - x) * far ** x * float(im.info.get('unit', 1))
    d[q == 0], d[q == 65535] = 0, 0
    return d.astype(np.float32)


def _group(split: str, folder: str, nyu_scenes) -> str:
    parts = folder.rstrip('/').split('/')
    if split == 'nyu':
        return nyu_scenes[int(parts[-1])]
    if split == 'diode_in':
        return parts[3]                                   # DIODE/val/indoors/scene_XXXXX/...
    return parts[-1]                                      # iBims names no scene: each photo is its own group


def arkit_items(split: str, limit: Optional[int] = None) -> Iterator[Dict]:
    """'arkit_dev' and 'hypersim_dev' (the ranking splits), or 'arkit_test' (laser scans; read once, at the end)."""
    root = SCRATCH / f"{split.split('_')[0]}_vga"
    rows = [json.loads(line) for line in (root / 'frames.jsonl').read_text().splitlines()]
    for r in [r for r in rows if r['split'] == split.split('_')[1]][:limit]:
        yield {'id': r['id'], 'group': r['group'], 'image': np.array(Image.open(root / r['image']).convert('RGB')),
               'depth': np.asarray(Image.open(root / r['depth']), np.float32) / 1000, 'K': np.array(r['K'], np.float32)}


def items(split: str, limit: Optional[int] = None) -> Iterator[Dict]:
    if split.startswith(('arkit_', 'hypersim_')):
        yield from arkit_items(split, limit)
        return
    nyu_scenes = json.loads(NYU_SCENES.read_text())['scenes'] if split == 'nyu' else None
    with zipfile.ZipFile(SCRATCH / 'bench' / f'{ARCHIVES[split]}.zip') as z:
        names = set(z.namelist())
        metas = sorted(n for n in names if n.endswith('/meta.json') and (split != 'diode_in' or '/indoors/' in n))
        for m in metas[:limit]:
            folder = m[:-len('meta.json')]
            image = next(folder + f for f in ('image.jpg', 'image.png') if folder + f in names)
            rgb = np.array(Image.open(io.BytesIO(z.read(image))).convert('RGB'))
            depth = decode_log_depth(z.read(folder + 'depth.png'))
            h, w = depth.shape
            assert rgb.shape == (h, w, 3), (m, rgb.shape, depth.shape)
            K = np.diag([w, h, 1.0]) @ np.array(json.loads(z.read(m))['intrinsics'], float)      # stored normalised
            yield {'id': folder.rstrip('/'), 'group': _group(split, folder, nyu_scenes), 'image': rgb, 'depth': depth, 'K': K.astype(np.float32)}


def image_metrics(pred: np.ndarray, depth: np.ndarray) -> Optional[Dict[str, float]]:
    """None when the truth has fewer than 100 scoreable pixels; all-NaN when the prediction is unusable there."""
    m = (depth >= MIN_DEPTH) & (depth <= MAX_DEPTH)
    if int(m.sum()) < 100:
        return None
    p, d = np.asarray(pred, np.float64)[m], np.asarray(depth, np.float64)[m]
    if not np.isfinite(p).all() or (p <= 0).any():
        return dict.fromkeys(METRICS, float('nan'))

    def both(q):
        return float(np.mean(np.abs(q - d) / d)), float(np.mean(np.maximum(q / d, d / q) < 1.25))
    absrel, d1 = both(p)
    absrel_si, d1_si = both(p * np.median(d / p))
    return {'absrel': absrel, 'd1': d1, 'absrel_si': absrel_si, 'd1_si': d1_si, 'size': float(abs(np.median(np.log(p / d))))}


def summarise(rows: List[Dict]) -> Dict[str, float]:
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[r['group']].append(r)
    out = {k: float(np.mean([r[k] for r in rows])) for k in METRICS}
    out.update({f'{k}_by_scene': float(np.mean([np.mean([r[k] for r in g]) for g in by_group.values()])) for k in METRICS})
    out.update(images=len(rows), scenes=len(by_group), failed=int(sum(r['absrel'] != r['absrel'] for r in rows)))
    return out


def score(predict: Callable, split: str, protocol: str = 'U', limit: Optional[int] = None, csv_path: Optional[Path] = None):
    """(summary, per-image rows)."""
    assert protocol in ('U', 'K')
    rows, skipped = [], 0
    for n, item in enumerate(items(split, limit)):
        pred = np.asarray(predict(item['image'], item['K'] if protocol == 'K' else None))
        assert pred.shape == item['depth'].shape, (item['id'], pred.shape, item['depth'].shape)
        m = image_metrics(pred, item['depth'])
        if m is None:
            skipped += 1
        else:
            rows.append({'id': item['id'], 'group': item['group'], **m})
        if n % 50 == 0:
            print(f'  {split} {n}', flush=True)
    if not rows:
        raise RuntimeError(f'{split}: no image could be scored')
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [','.join(['id', 'group', *METRICS])] + [','.join([r['id'], r['group'], *(repr(r[k]) for k in METRICS)]) for r in rows]
        csv_path.write_text('\n'.join(lines) + '\n')
    return {**summarise(rows), 'skipped': skipped, 'protocol': protocol}, rows
