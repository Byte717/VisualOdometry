"""Encode only the unlocked D001 RGB. New shape probes use frozen token features."""

import argparse
import hashlib
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data


def encode(rows, limit, destination):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HOME'] = str(data.SCRATCH / 'hf')
    os.environ['TORCH_HOME'] = str(data.SCRATCH / 'torch')
    from depthModelMax.v4.evaluation import feed_image
    from research_reset.models import moge_adapter as ma

    torch.set_num_threads(3)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model, info = ma.load_moge2('moge2_vitl', device, verify=True)
    if info['sha256'] != data.SHA:
        raise ValueError(f"Unexpected ViT-L checkpoint {info['sha256']}")
    rng = np.random.default_rng(data.SEED)
    projection = torch.tensor(rng.standard_normal((1024, 48), dtype=np.float32) / 32)
    destination.mkdir(exist_ok=True, parents=True)
    print(f'device={device} checkpoint={info["sha256"]} frames={len(rows)}', flush=True)
    start = time.monotonic()
    with torch.inference_mode():
        for i, (sid, row) in enumerate(rows.items()):
            if i >= limit or time.monotonic() - start > 480:
                break
            path = destination / f'{sid}.npz'
            if path.exists():
                continue
            with np.load(data.COHORT / row['domain'] / f"{row['index']:03d}.npz", allow_pickle=False) as sample:
                rgb = sample['rgb']
            if hashlib.sha256(rgb.tobytes()).hexdigest() != row['rgb_sha256']:
                raise ValueError(f'Input digest mismatch: {sid}')
            image, _ = feed_image(rgb, 'common', None, torch.device('cpu'), short=384)
            enc = ma.encode(model, image[None].to(device), 1800)
            features = enc['features'].float().cpu()
            projected = features.permute(0, 2, 3, 1) @ projection
            pooled = F.adaptive_avg_pool2d(projected.permute(0, 3, 1, 2), data.GRID)
            context = F.avg_pool2d(pooled, 3, stride=1, padding=1, count_include_pad=False)
            tokens = enc['base_h'] * enc['base_w']
            if not torch.isfinite(pooled).all():
                raise ArithmeticError(f'Nonfinite features: {sid}')
            with path.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream, local=pooled[0].permute(1, 2, 0).numpy(),
                                    context=context[0].permute(1, 2, 0).numpy(), tokens=tokens)
            path.with_suffix('.part').replace(path)
            driver = torch.mps.driver_allocated_memory() if device == 'mps' else 0
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if i % 10 == 0:
                print(f'{i + 1}/{len(rows)} {sid} tokens={tokens} t={time.monotonic()-start:.1f}s '
                      f'rss={rss} driver={driver}', flush=True)
            if driver > 18_000_000_000 or rss > 9_000_000_000:
                raise MemoryError(f'Cache memory ceiling, rss={rss} driver={driver}')
            if device == 'mps' and i % 10 == 0:
                torch.mps.empty_cache()
    complete = sum((destination / f'{sid}.npz').exists() for sid in rows)
    print(f'complete_files={complete} wall_s={time.monotonic()-start:.2f}', flush=True)
    return 0 if complete >= min(limit, len(rows)) else 1


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=191)
    parser.add_argument('--order', choices=('balanced', 'manifest'), default='balanced')
    args = parser.parse_args(argv[1:])
    rows, _ = data.cohort()
    if args.order == 'balanced':
        by_domain = {domain: [key for key in rows if rows[key]['domain'] == domain]
                     for domain in sorted({r['domain'] for r in rows.values()})}
        ids = [keys[i] for i in range(max(map(len, by_domain.values()))) for keys in by_domain.values() if i < len(keys)]
        rows = {key: rows[key] for key in ids}
    return encode(rows, args.limit, Path(data.SCRATCH / 'features'))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
