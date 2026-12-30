"""Score a trained run on each photo and its mirror image, log depths averaged (PREREG stage 16, a secondary reading).

    python -m research_reset.match.remote.flip --run NAME --source TRAINED_RUN          # reference_fit* sources as usual

Development photos only.  The same code for every design; it costs two forward passes a photo.
"""
from __future__ import annotations

import argparse

import numpy as np

from research_reset.match import bench, train
from research_reset.match.remote import camera


def mirrored(predict):
    """predict(image, K) over the photo and its mirror image; the camera is mirrored with it (pixels counted from 0)."""
    def both(image, K):
        flipped = None
        if K is not None:
            flipped = np.array(K, np.float32)
            flipped[0, 2] = image.shape[1] - 1 - flipped[0, 2]
        a = predict(image, K)
        b = predict(np.ascontiguousarray(image[:, ::-1]), flipped)[:, ::-1]
        return np.ascontiguousarray(np.sqrt(np.clip(a, 1e-6, None) * np.clip(b, 1e-6, None)))
    return both


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--source', required=True, help='the trained run whose weights are scored')
    a = ap.parse_args(argv[1:])
    device = bench.pick_device(None)
    model = camera.load_model(a.source, device).to(device).eval()
    out = train.CAMPAIGN / 'experiments' / a.run
    out.mkdir(parents=True, exist_ok=True)
    predict = mirrored(train.predictor(model, device))
    result = {'status': 'scoring', 'config': {'model': 'mirrored', 'weights_of': a.source},
              'code_sha256': train.code_digest(), 'params': sum(p.numel() for p in model.parameters()), 'splits': {}}
    for split in train.DEV:
        for protocol in ('U', 'K'):
            summary, _ = bench.score(predict, split, protocol, csv_path=out / ('per_image_%s_%s.csv' % (split, protocol)))
            result['splits']['%s_%s' % (split, protocol)] = summary
            train.write(out / 'result.json', result)
            print(a.run, split, protocol, {k: round(summary[k], 4) for k in ('absrel', 'absrel_si', 'size')}, flush=True)
    result['status'] = 'complete'
    train.write(out / 'result.json', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
