"""Does a model read the focal length from the picture, or guess the usual camera?  A diagnostic: it never ranks or selects.

    python -m research_reset.match.focal_test <run> [<run> ...]      # or released_moge2_vits

Two numbers per model, camera unknown (protocol U), on every k-th photo of four sets:
  error     median |predicted fx / true fx - 1|
  response  centre-crop by z and resize back, so the true fx grows by exactly z; median of predicted fx(crop) / fx(whole).
            Ideal z; a model that guesses one camera scores 1.0.  The whole photo is shrunk and enlarged by the same z first,
            so both pictures are equally blurred and blur cannot give the zoom away.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
import torch

from research_reset.match import bench, data
from research_reset.match.check import build
from research_reset.match.train import CAMPAIGN, RUNS, write

SPLITS = ('arkit_dev', 'hypersim_dev', 'nyu', 'ibims')
PER_SPLIT, PER_SPLIT_RESPONSE, ZOOMS = 60, 25, (1.25, 1.6)


def photos():
    """{split: [(RGB at training width, true fx at that size), ...]}"""
    out = {}
    for split in SPLITS:
        items = list(bench.items(split))
        kept = []
        for item in items[::max(1, len(items) // PER_SPLIT)][:PER_SPLIT]:
            image, (h, w) = item['image'], item['image'].shape[:2]
            scale = min(1.0, data.W / w)
            small = image if scale == 1 else cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            kept.append((small, float(item['K'][0, 0]) * small.shape[1] / w))
        out[split] = kept
    return out


def crop(image, z):
    h, w = image.shape[:2]
    ch, cw = int(round(h / z)), int(round(w / z))
    y, x = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(image[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def blurred(image, z):
    h, w = image.shape[:2]
    small = cv2.resize(image, (int(round(w / z)), int(round(h / z))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def predictor(name, device):
    """image (H, W, 3) uint8 -> predicted fx in its pixels."""
    if name.startswith('released_'):
        from research_reset.models import moge_adapter
        from research_reset.training import compat
        compat.install()
        size = name.split('_', 1)[1]
        moge_adapter.CHECKPOINTS.setdefault(size, bench.SCRATCH / 'weights/moge-2-vits-normal.pt')
        model, _ = moge_adapter.load_moge2(size, device=str(device))

        def fx(image):
            x = torch.from_numpy(image).permute(2, 0, 1).to(device).float() / 255
            out = model.infer(x, apply_mask=False, resolution_level=9, use_fp16=False)
            return float(out['intrinsics'][0, 0]) * image.shape[1]
        return fx
    cfg = json.loads((CAMPAIGN / 'experiments' / name / 'config.json').read_text())['config']
    model = build(cfg['model'])
    model.load_state_dict(torch.load(RUNS / name / 'last.pt', map_location='cpu', weights_only=True)['model'])
    model.to(device).eval()

    def fx(image):
        x = torch.from_numpy(image.astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous().to(device)
        return float(model.predict(x, None)['K'][0, 0, 0])
    return fx


@torch.no_grad()
def measure(fx, sets):
    out = {'error': {}, 'ratio': {}, 'response': {}}
    for split, kept in sets.items():
        ratio = np.array([fx(image) / true for image, true in kept])
        out['error'][split] = float(np.median(np.abs(ratio - 1)))
        out['ratio'][split] = float(np.median(ratio))
    sample = [image for kept in sets.values() for image, _ in kept[:PER_SPLIT_RESPONSE]]
    for z in ZOOMS:
        out['response'][str(z)] = float(np.median([fx(crop(i, z)) / fx(blurred(i, z)) for i in sample]))
    out['photos'] = {'error': {s: len(v) for s, v in sets.items()}, 'response': len(sample)}
    return out


def main(argc: int, *argv: str) -> int:
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    sets = photos()
    for name in argv[1:]:
        result = {'model': name, **measure(predictor(name, device), sets)}
        write(CAMPAIGN / 'experiments' / f'FOCAL_{name}' / 'result.json', result)
        print(json.dumps({k: ({s: round(x, 3) for s, x in v.items()} if isinstance(v, dict) and k != 'photos' else v)
                          for k, v in result.items()}), flush=True)
        if device.type == 'mps':
            torch.mps.empty_cache()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
