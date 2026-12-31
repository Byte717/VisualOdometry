"""Camera and resolution consistency of the predicted depth (PREREG stage 21).  Inference only.

    python -m research_reset.match.remote.consistency --out DIR --runs a__long,b__long [--stride 2] [--probe]
    python -m research_reset.match.remote.consistency --out DIR --compare new1,new2 --with base1,base2      # paired, no model needed

A photo is changed in a way that keeps its scene points in known places: `zoom` (central part 1/1.3 enlarged to the original size), `wide` (central 16:9
band), `square` (central 1:1), `half` (the whole photo at half the resolution), `corner` (top-left 75 %, principal point off-centre).  The camera K changes with the
photo exactly (crop shifts the principal point, resize scales focal and principal point).  For each photo and change, with the camera guessed (U) and with the true cameras
given (K): consistency = mean over the corresponding labelled pixels of |log(D_changed / D_original)|, the original prediction resampled to the changed grid; the signed mean
(bias); raw and scale-aligned AbsRel against the changed labels; and for U the error of the guessed focal's shift against the ideal log(s W / W_new).
Per-photo rows go to DIR/<run>/consistency_<set>.csv.  `--probe` (models with a camera in their encoder): the true K in the encoder replaced by the nominal camera (f = 0.9 W)
or by a focal 1.3 x too long, accuracy under protocol K on the unchanged photos: does the model use the camera it is given?
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from research_reset.match import bench, train
from research_reset.match.remote import camera, diagnose

SETS = ('arkit_dev', 'hypersim_dev')
CONDITIONS = ('zoom', 'wide', 'square', 'half', 'corner')
FIELDS = ('id', 'group', 'cond', 'protocol', 'consistency', 'bias', 'absrel', 'absrel_si', 'focal_error')


def geometry(cond: str, h: int, w: int):
    """(x0, y0, crop width, crop height, new width, new height): the crop's origin in the original photo and the size it is resized to."""
    if cond == 'zoom':
        cw, ch = round(w / 1.3), round(h / 1.3)
        return (w - cw) // 2, (h - ch) // 2, cw, ch, w, h
    if cond == 'wide':
        ch = round(w * 9 / 16)
        return 0, (h - ch) // 2, w, ch, w, ch
    if cond == 'square':
        return (w - h) // 2, 0, h, h, h, h
    if cond == 'half':
        return 0, 0, w, h, w // 2, h // 2
    if cond == 'corner':
        cw, ch = round(w * .75), round(h * .75)
        return 0, 0, cw, ch, cw, ch
    raise ValueError(cond)


def change(image, depth, K, cond):
    h, w = depth.shape
    x0, y0, cw, ch, nw, nh = geometry(cond, h, w)
    sx, sy = nw / cw, nh / ch
    flag = cv2.INTER_AREA if sx < 1 else cv2.INTER_LINEAR
    image2 = cv2.resize(image[y0:y0 + ch, x0:x0 + cw], (nw, nh), interpolation=flag) if (nw, nh) != (cw, ch) else image[y0:y0 + ch, x0:x0 + cw]
    depth2 = cv2.resize(depth[y0:y0 + ch, x0:x0 + cw], (nw, nh), interpolation=cv2.INTER_NEAREST) if (nw, nh) != (cw, ch) else depth[y0:y0 + ch, x0:x0 + cw]
    K2 = K.copy().astype(np.float64)
    K2[0, 2], K2[1, 2] = K2[0, 2] - x0, K2[1, 2] - y0
    K2[0] *= sx
    K2[1] *= sy
    return image2, depth2, K2.astype(np.float32), (x0, y0, sx, sy)


def align(pred0, geo, shape):
    """The original prediction resampled onto the changed photo's pixel grid (and where that lands inside the original)."""
    x0, y0, sx, sy = geo
    nh, nw = shape
    mx = (x0 + (np.arange(nw) + .5) / sx - .5).astype(np.float32)[None].repeat(nh, 0)
    my = (y0 + (np.arange(nh) + .5) / sy - .5).astype(np.float32)[:, None].repeat(nw, 1)
    return cv2.remap(pred0.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def predict(model, device, image, K):
    """(depth, estimated fx / width or None); K None = camera guessed."""
    if K is None:
        return diagnose.infer(model, device, image)
    return train.predictor(model, device)(image, K), None


@torch.no_grad()
def measure(model, device, split, stride):
    rows = {}
    for n, item in enumerate(bench.items(split)):
        if n % stride:
            continue
        image, depth, K, h, w = item['image'], item['depth'], item['K'], *item['depth'].shape
        base = {p: predict(model, device, image, K if p == 'K' else None) for p in 'UK'}
        for cond in CONDITIONS:
            image2, depth2, K2, geo = change(image, depth, K, cond)
            nh, nw = depth2.shape
            ideal = float(np.log(geo[2] * w / nw))                      # shift of log(fx / W) of an exact camera
            for p in 'UK':
                d2, f2 = predict(model, device, image2, K2 if p == 'K' else None)
                d0 = align(base[p][0], geo, (nh, nw))
                m = (depth2 >= bench.MIN_DEPTH) & (depth2 <= bench.MAX_DEPTH) & np.isfinite(d2) & np.isfinite(d0) & (d2 > 0) & (d0 > 0)
                if int(m.sum()) < 100:
                    continue
                ratio = np.log(d2[m] / d0[m])
                met = bench.image_metrics(d2, depth2)
                focal = float('nan') if p == 'K' or base['U'][1] is None or f2 is None else float(np.log(f2 / base['U'][1]) - ideal)
                rows.setdefault(cond, []).append({'id': item['id'], 'group': item['group'], 'cond': cond, 'protocol': p, 'consistency': float(np.abs(ratio).mean()),
                                                  'bias': float(ratio.mean()), 'absrel': met['absrel'], 'absrel_si': met['absrel_si'], 'focal_error': focal})
    return [r for c in CONDITIONS for r in rows.get(c, [])]


@torch.no_grad()
def probe(model, device, split, stride):
    """Accuracy with the true K, with the encoder's camera replaced by the nominal one, and by a focal 1.3 x too long (read-out always uses the true K)."""
    if not hasattr(getattr(model, 'encoder', None), 'force'):
        return []
    rows = []
    for n, item in enumerate(bench.items(split)):
        if n % stride:
            continue
        image, K = item['image'], item['K']
        h, w = image.shape[:2]
        nominal, longer = K.copy(), K.copy()
        nominal[0, 0] = nominal[1, 1] = .9 * w
        nominal[0, 2], nominal[1, 2] = (w - 1) / 2, (h - 1) / 2
        longer[0, 0] *= 1.3
        longer[1, 1] *= 1.3
        for name, forced in (('true', None), ('nominal', nominal), ('focal x1.3', longer)):
            model.encoder.force = None if forced is None else torch.from_numpy(forced)[None].to(device)
            met = bench.image_metrics(train.predictor(model, device)(image, K), item['depth'])
            rows.append({'id': item['id'], 'group': item['group'], 'cond': 'probe', 'protocol': name, 'consistency': float('nan'), 'bias': float('nan'),
                         'absrel': met['absrel'], 'absrel_si': met['absrel_si'], 'focal_error': float('nan')})
        model.encoder.force = None
    return rows


def write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read(path: Path) -> list:
    with path.open() as f:
        return [{k: (v if k in ('id', 'group', 'cond', 'protocol') else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def interval(by_photo: dict, draws: int = 2000) -> list:
    """[mean over scenes of the photo means, 2.5 %, 97.5 %] with scenes resampled; by_photo: {(id, group): value}."""
    scenes = {}
    for (_, g), v in by_photo.items():
        scenes.setdefault(g, []).append(v)
    means = np.array([np.mean(v) for v in scenes.values()])
    rng = np.random.default_rng(0)
    boot = means[rng.integers(0, len(means), size=(draws, len(means)))].mean(1)
    return [float(means.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def averaged(folder: Path, runs: list, split: str) -> dict:
    """{(cond, protocol): {(id, group): value}} for 'consistency', averaged over the runs (seeds) per photo."""
    out = {}
    for run in runs:
        for r in read(folder / run / ('consistency_%s.csv' % split)):
            if r['cond'] != 'probe':
                out.setdefault((r['cond'], r['protocol']), {}).setdefault((r['id'], r['group']), []).append(r['consistency'])
    return {k: {i: float(np.mean(v)) for i, v in d.items()} for k, d in out.items()}


def compare(folder: Path, new: list, base: list) -> dict:
    """Per set and protocol: the index (mean over the five changes) of each side, the relative reduction, and the intervals over scenes of the paired difference."""
    result = {}
    for split in SETS:
        a, b = averaged(folder, new, split), averaged(folder, base, split)
        for p in 'UK':
            ids = None
            for c in CONDITIONS:
                got = set(a.get((c, p), {})) & set(b.get((c, p), {}))
                ids = got if ids is None else ids & got
            if not ids:
                continue
            index = lambda d: {i: float(np.mean([d[(c, p)][i] for c in CONDITIONS])) for i in ids}
            ia, ib = index(a), index(b)
            diff = {i: ia[i] - ib[i] for i in ids}
            result['%s/%s' % (split, p)] = {'photos': len(ids), 'new': interval(ia), 'base': interval(ib), 'difference': interval(diff),
                                            'relative_reduction': 1 - float(np.mean(list(ia.values())) / np.mean(list(ib.values()))),
                                            'by_change': {c: {'new': float(np.mean([a[(c, p)][i] for i in ids])), 'base': float(np.mean([b[(c, p)][i] for i in ids]))} for c in CONDITIONS}}
    return result


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default='')
    ap.add_argument('--stride', type=int, default=2, help='every n-th development photo (2 keeps all scenes, half the photos)')
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--run', default='', help='the queue job name: result.json of this run then records that the measurement finished')
    ap.add_argument('--compare', default='')
    ap.add_argument('--with', dest='base', default='')
    a = ap.parse_args(argv[1:])
    out = Path(a.out)
    if a.compare:
        res = compare(out, a.compare.split(','), a.base.split(','))
        (out / ('compare_%s_vs_%s.json' % (a.compare.split(',')[0], a.base.split(',')[0]))).write_text(json.dumps(res, indent=1) + '\n')
        for k, v in res.items():
            print('%-16s photos %3d  index new %.4f [%.4f, %.4f]  base %.4f  reduction %+.1f %%  paired difference %+.4f [%+.4f, %+.4f]' % (
                k, v['photos'], *v['new'], v['base'][0], 100 * v['relative_reduction'], *v['difference']))
        return 0
    device = bench.pick_device('cuda' if torch.cuda.is_available() else None)
    for run in a.runs.split(','):
        model = camera.load_model(run, device)
        for split in SETS:
            rows = measure(model, device, split, a.stride) + (probe(model, device, split, a.stride) if a.probe else [])
            write(out / run / ('consistency_%s.csv' % split), rows)
            print(run, split, {c: round(float(np.mean([r['consistency'] for r in rows if r['cond'] == c and r['protocol'] == 'U'])), 4) for c in CONDITIONS}, flush=True)
    if a.run:
        done = train.CAMPAIGN / 'experiments' / a.run
        done.mkdir(parents=True, exist_ok=True)
        train.write(done / 'result.json', {'status': 'complete', 'kind': 'consistency', 'runs': a.runs.split(','), 'folder': str(out.name), 'stride': a.stride, 'probe': a.probe})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
