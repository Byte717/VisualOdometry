"""Is a model's size offset on real photos real, and what does one constant per model do to the development score?

    python -m research_reset.match.remote.calibrate --out FILE.json [--runs a__long,b__long] [--shrink 0.8]

Calibration photos: PHOTOS per newly downloaded ARKit room (never seen by a model trained on the old photos, and not in
the confirmation set), picked by hash.  For each model, the constant exp(c) on its predicted depth that gives the lowest
room-balanced raw AbsRel there is found, then applied unchanged to arkit_dev and hypersim_dev.  Only training rooms'
labels are used for c.  reference_fit is the MoGe-2 copy's weights through the fitted readout.  --shrink instead measures
whether the grey border moves predicted size: development photos shrunk on a grey canvas, camera adjusted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from research_reset.match import bench, data, train, variants_loss
from research_reset.match.remote import diagnose

PHOTOS, STRIDE = 2, 8
GRID = np.arange(-0.40, 0.3001, 0.005)
DEFAULT = 'detail12_moge5__long,detail12__long,reference_fit,detail_vitb__long'


def load_model(run: str, device):
    if run == 'reference_fit':
        model, weights = variants_loss.ReferenceFit(), 'moge_s__long'
    else:
        model, weights = diagnose.build(run.split('__')[0]), run
    saved = torch.load(train.RUNS / weights / 'last.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'])
    return model.to(device).eval()


def calibration_rows() -> list:
    merged = bench.REPO / 'DepthModelMax_Research/.scratch/merged_train_20261229/arkit/frames.jsonl'
    rows = [json.loads(line) for line in merged.read_text().splitlines()]
    rooms = defaultdict(list)
    for r in rows:
        if 'more_data_20261228' in r['image']:
            rooms[r['group']].append(r)
    key = lambda r: hashlib.sha256(('calibrate:' + r['id']).encode()).hexdigest()
    return [r for room in sorted(rooms) for r in sorted(rooms[room], key=key)[:PHOTOS]]


def labelled(pred, depth):
    m = (depth >= bench.MIN_DEPTH) & (depth <= bench.MAX_DEPTH)
    return (pred[m].astype(np.float64), depth[m].astype(np.float64)) if m.sum() >= 100 else (None, None)


def balanced(values: dict) -> float:
    return float(np.mean([np.mean(v, axis=0) for v in values.values()]))


def dev_scores(predict, factor: float) -> dict:
    out = {}
    for split in ('arkit_dev', 'hypersim_dev'):
        raw, offset = [], []
        for item in bench.items(split):
            p, d = labelled(predict(item['image'], None), item['depth'])
            raw.append(np.mean(np.abs(p * factor - d) / d))
            offset.append(float(np.log(np.median(p) / np.median(d))))
        out[split] = {'raw': float(np.mean(raw)), 'offset': float(np.mean(offset)), 'photos': len(raw)}
    out['dev'] = (out['arkit_dev']['raw'] + out['hypersim_dev']['raw']) / 2
    return out


def shrunk(predict, factor: float):
    """The photo at `factor` of its size in the middle of a grey canvas; the answer is cut back and enlarged."""
    def run(image, K):
        h, w = image.shape[:2]
        sh, sw = round(h * factor), round(w * factor)
        y, x = (h - sh) // 2, (w - sw) // 2
        canvas = np.empty_like(image)
        canvas[:] = np.round(data.MEAN * 255).astype(np.uint8)
        canvas[y:y + sh, x:x + sw] = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
        depth = predict(canvas, None)
        return cv2.resize(depth[y:y + sh, x:x + sw], (w, h), interpolation=cv2.INTER_LINEAR)
    return run


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default=DEFAULT)
    ap.add_argument('--shrink', type=float, default=None)
    a = ap.parse_args(argv[1:])
    device = bench.pick_device(None)
    out = Path(a.out)
    result = json.loads(out.read_text()) if out.exists() else {}
    rows = [] if a.shrink else calibration_rows()
    for run in a.runs.split(','):
        predict = train.predictor(load_model(run, device), device)
        if a.shrink:
            # the labelled depth is unchanged, but a smaller picture of it needs a shorter focal length: compare shapes of
            # the answer, not the camera.  The model guesses the camera itself in both cases.
            plain, small = dev_scores(predict, 1.0), dev_scores(shrunk(predict, a.shrink), 1.0)
            result[run] = {'plain': plain, 'shrunk': small}
            print(run, {s: round(small[s]['offset'] - plain[s]['offset'], 3) for s in ('arkit_dev', 'hypersim_dev')}, flush=True)
        else:
            curve, offset, raw = defaultdict(list), defaultdict(list), defaultdict(list)
            for r in rows:
                image = cv2.cvtColor(cv2.imread(r['image']), cv2.COLOR_BGR2RGB)
                depth = cv2.imread(r['depth'], cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
                p, d = labelled(predict(image, None), depth)
                if p is None:
                    continue
                offset[r['group']].append(float(np.log(np.median(p) / np.median(d))))
                raw[r['group']].append(float(np.mean(np.abs(p - d) / d)))
                curve[r['group']].append(np.abs(np.exp(GRID)[:, None] * p[::STRIDE] / d[::STRIDE] - 1).mean(axis=1))
            total = np.mean([np.mean(v, axis=0) for v in curve.values()], axis=0)
            c = float(GRID[int(np.argmin(total))])
            per_room = np.array([np.mean(v) for v in offset.values()])
            result[run] = {'calibration': {'rooms': len(per_room), 'offset': float(per_room.mean()),
                                           'offset_se': float(per_room.std(ddof=1) / np.sqrt(len(per_room))),
                                           'raw': balanced(raw), 'c': c},
                           'dev_plain': dev_scores(predict, 1.0), 'dev_calibrated': dev_scores(predict, float(np.exp(c)))}
            print(run, 'offset %+.3f +- %.3f, c %+.3f, dev %.4f -> %.4f' % (
                result[run]['calibration']['offset'], result[run]['calibration']['offset_se'], c,
                result[run]['dev_plain']['dev'], result[run]['dev_calibrated']['dev']), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + '\n')
        torch.cuda.empty_cache() if device.type == 'cuda' else None
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
