"""Single-image inference from a published, self-contained V5 model directory."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def load(device='cuda:0', resolution='native'):
    import torch
    from moge.model.v2 import MoGeModel
    if __package__:
        from .decomposition import StudentEstimator, make_student
    else:
        from decomposition import StudentEstimator, make_student
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'config.json').read_text())
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu explicitly')
    if cfg['kind'] == 'moge':
        if __package__:
            from ..v4.estimators import MoGeEstimator
        else:
            from estimators import MoGeEstimator
        return MoGeEstimator(root / cfg['weights'], 'MoGe-2', device,
                             name=cfg['name'], num_tokens=cfg['tokens'][resolution])
    blob = torch.load(root / cfg['weights'], map_location='cpu', weights_only=True)
    base = MoGeModel(**blob['moge_model_config']).to(device)
    student = make_student(base, cfg['spec'], cfg['arm'])
    student.load_state_dict(blob['model'], strict=True)
    return StudentEstimator(student, device, cfg['tokens'][resolution])


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mask', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resolution', default='native', choices=('native', 'common'))
    parser.add_argument('--intrinsics', nargs=4, type=float, metavar=('FX', 'FY', 'CX', 'CY'))
    args = parser.parse_args(argv[1:argc])

    import numpy as np
    from PIL import Image

    if args.image.suffix.lower() == '.npy':
        image = np.load(args.image, allow_pickle=False)
    else:
        with Image.open(args.image) as pil:
            image = np.asarray(pil.convert('RGB'))
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('image must be uint8 RGB')
    K = args.intrinsics
    if K is not None and (not all(math.isfinite(k) for k in K) or min(K[:2]) <= 0
                          or not 0 <= K[2] <= image.shape[1] or not 0 <= K[3] <= image.shape[0]):
        raise ValueError('expected positive focal lengths and principal point on the input grid')
    estimator = load(args.device, args.resolution)
    output = estimator.predict(image, K)
    if not bool(output.valid.any()):
        raise RuntimeError('model returned no valid metric depths')
    if 'moge.model.v3' in sys.modules:
        raise RuntimeError('unexpected teacher import')
    np.save(args.output, output.depth.cpu().numpy().astype(np.float32, copy=False))
    if args.mask:
        np.save(args.mask, output.valid.cpu().numpy())
    print(json.dumps({'shape': list(output.depth.shape), 'depth': 'planar meters', 'invalid': 0,
                      'valid_pixels': int(output.valid.sum()), 'camera': output.meta['camera'], 'teacher_loaded': False}))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
