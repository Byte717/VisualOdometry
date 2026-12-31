"""Where does a model's relative geometry lose?  Inference only, on the development photos only.

    python -m research_reset.match.remote.geometry --out FOLDER --runs a__long,reference_fit_x__long [--limit N]
    python -m research_reset.match.remote.geometry --out FOLDER --compare a__long,a_s1__long --with b__long,b_s1__long

For each photo, with e = log(predicted depth) - log(true depth) on the valid pixels (true depth between bench.MIN_DEPTH and
bench.MAX_DEPTH), under both protocols (U: camera guessed, K: camera given, the "oracle focal" reading):

  bands   e split by nested cells, so that mean(e^2) = global + coarse + mid + fine exactly:
            global  mean(e)^2                    (the size of the whole scene: what an oracle global scale removes)
            coarse  cell means over 80 x 80 px cells (an 8 x 6 layout at 640 x 480) minus the global mean
            mid     means over 20 x 20 px cells minus the 80 px cell means
            fine    e minus the 20 px cell means (detail finer than 20 px)
          The cells are the ones a coarse-plus-fine decoder would use; a cell is its valid pixels only.
  edges   true-depth jumps: a pixel pair with |log depth difference| > EDGE_JUMP (0.1, about 10 %) marks both pixels; the
          marked pixels grown by EDGE_GROW (2 px) are "boundary", all other valid pixels "smooth".  Scale-aligned AbsRel on
          each, and the F1 of predicted jumps against true ones within EDGE_TOL (2 px).
  strata  true depth in [MIN, 1), [1, 2), [2, 4), [4, 8), [8, MAX]: pixel counts and sums for raw and scale-aligned AbsRel.
  cells20 scale-aligned AbsRel after both depths are averaged (in log) over the 20 px cells that are at least half valid:
          the geometry that survives at 1/20 resolution, against the full-resolution value.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from research_reset.match import bench

COARSE, MID = 80, 20
EDGE_JUMP, EDGE_GROW, EDGE_TOL = 0.1, 2, 2
STRATA = (None, 1.0, 2.0, 4.0, 8.0, None)               # the outer ends are bench.MIN_DEPTH and bench.MAX_DEPTH
BANDS = ('global', 'coarse', 'mid', 'fine')


def block_mean(x: np.ndarray, valid: np.ndarray, cell: int) -> np.ndarray:
    """Mean of x over the valid pixels of each cell x cell block, broadcast back to the image (0 where a block has none)."""
    h, w = x.shape
    ids = (np.arange(h) // cell)[:, None] * ((w + cell - 1) // cell) + (np.arange(w) // cell)[None, :]
    n = int(ids.max()) + 1
    count = np.bincount(ids[valid], minlength=n)
    total = np.bincount(ids[valid], weights=x[valid], minlength=n)
    return (total / np.maximum(count, 1))[ids]


def band_energies(e: np.ndarray, valid: np.ndarray) -> dict:
    """Mean squared log error per band; the four values add up to mean(e^2) over the valid pixels."""
    e = np.where(valid, e, 0.0)
    g = float(e[valid].mean())
    m80, m20 = block_mean(e, valid, COARSE), block_mean(e, valid, MID)
    parts = {'global': np.full_like(e, g), 'coarse': m80 - g, 'mid': m20 - m80, 'fine': e - m20}
    return {k: float(np.mean(v[valid] ** 2)) for k, v in parts.items()}


def jumps(logd: np.ndarray, valid: np.ndarray, threshold: float = EDGE_JUMP) -> np.ndarray:
    """Pixels that belong to a pair of valid neighbours whose log depths differ by more than the threshold."""
    out = np.zeros(logd.shape, bool)
    dx = (np.abs(logd[:, 1:] - logd[:, :-1]) > threshold) & valid[:, 1:] & valid[:, :-1]
    dy = (np.abs(logd[1:] - logd[:-1]) > threshold) & valid[1:] & valid[:-1]
    out[:, 1:] |= dx
    out[:, :-1] |= dx
    out[1:] |= dy
    out[:-1] |= dy
    return out


def grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    k = 2 * pixels + 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def edge_f1(pred_logd: np.ndarray, true_edges: np.ndarray, valid: np.ndarray):
    """F1 of the predicted jumps against the true ones, each within EDGE_TOL pixels of the other; None with no true jump."""
    if not true_edges.any():
        return None
    found = jumps(pred_logd, np.ones_like(valid)) & valid
    precision = float((grow(true_edges, EDGE_TOL)[found]).mean()) if found.any() else 0.0
    recall = float((grow(found, EDGE_TOL)[true_edges]).mean())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def absrel(p: np.ndarray, d: np.ndarray) -> float:
    return float(np.mean(np.abs(p - d) / d)) if d.size else float('nan')


def photo(pred: np.ndarray, depth: np.ndarray) -> dict:
    """Every measurement of one photo under one protocol; None when too few valid pixels or an unusable prediction."""
    valid = (depth >= bench.MIN_DEPTH) & (depth <= bench.MAX_DEPTH)
    if int(valid.sum()) < 100 or not np.isfinite(pred[valid]).all() or (pred[valid] <= 0).any():
        return None
    p, d = np.asarray(pred, np.float64), np.asarray(depth, np.float64)
    logp, logd = np.log(np.where(valid, p, 1.0)), np.log(np.where(valid, d, 1.0))
    e = logp - logd
    scale = float(np.exp(-np.median(e[valid])))                      # the oracle global scale (median, as image_metrics)
    out = {'absrel': absrel(p[valid], d[valid]), 'absrel_si': absrel(scale * p[valid], d[valid]),
           'size': abs(float(np.median(e[valid])))}
    out.update({'e2_' + k: v for k, v in band_energies(e, valid).items()})
    true_edges = jumps(logd, valid)
    boundary = grow(true_edges, EDGE_GROW) & valid
    smooth = valid & ~grow(true_edges, EDGE_GROW)
    out['boundary_share'] = float(boundary.sum() / valid.sum())
    out['absrel_si_boundary'] = absrel(scale * p[boundary], d[boundary]) if boundary.any() else None
    out['absrel_si_smooth'] = absrel(scale * p[smooth], d[smooth]) if smooth.any() else None
    out['edge_f1'] = edge_f1(logp, true_edges, valid)
    ids = (np.arange(depth.shape[0]) // MID)[:, None] * ((depth.shape[1] + MID - 1) // MID) + (np.arange(depth.shape[1]) // MID)[None, :]
    count = np.bincount(ids[valid], minlength=int(ids.max()) + 1)
    keep = count >= MID * MID // 2
    cp = np.bincount(ids[valid], weights=logp[valid], minlength=count.size)[keep] / count[keep]
    cd = np.bincount(ids[valid], weights=logd[valid], minlength=count.size)[keep] / count[keep]
    out['cells20_absrel_si'] = absrel(np.exp(cp - np.median(cp - cd)), np.exp(cd)) if keep.sum() >= 10 else None
    edges = [bench.MIN_DEPTH if s is None else s for s in STRATA[:-1]] + [bench.MAX_DEPTH + 1e-6]
    for i in range(len(edges) - 1):
        m = valid & (d >= edges[i]) & (d < edges[i + 1])
        out['n_%d' % i] = int(m.sum())
        out['raw_%d' % i] = float(np.sum(np.abs(p[m] - d[m]) / d[m]))
        out['si_%d' % i] = float(np.sum(np.abs(scale * p[m] - d[m]) / d[m]))
        out['signed_%d' % i] = float(np.sum(e[m]))
    return out


def summarise(rows: list) -> dict:
    """Image means of the scalar measurements; pixel-pooled means for the depth strata."""
    out = {'images': len(rows)}
    for key in rows[0]:
        if key in ('id', 'group') or (key.split('_')[0] in ('n', 'raw', 'si', 'signed') and key.split('_')[-1].isdigit()):
            continue
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key] = float(np.mean(values)) if values else None
    for i in range(len(STRATA) - 1):
        n = sum(r['n_%d' % i] for r in rows)
        out['stratum_%d' % i] = {'pixels': n, 'absrel': sum(r['raw_%d' % i] for r in rows) / n if n else None,
                                 'absrel_si': sum(r['si_%d' % i] for r in rows) / n if n else None,
                                 'signed_log': sum(r['signed_%d' % i] for r in rows) / n if n else None}
    return out


def measure(model, split: str, device, limit=None) -> dict:
    import torch
    rows = {'U': [], 'K': []}
    with torch.no_grad():
        for item in bench.items(split, limit):
            x = torch.from_numpy(item['image'].astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous().to(device)
            for protocol, given in (('U', None), ('K', torch.from_numpy(item['K'])[None].to(device))):
                got = photo(model.predict(x, given)['depth'][0].float().cpu().numpy(), item['depth'])
                if got is not None:
                    rows[protocol].append({'id': item['id'], 'group': item['group'], **got})
    return rows


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list:
    """The rows as numbers (None for an empty cell); e2_shape = coarse + mid + fine is added: the energy a scale fix leaves."""
    out = []
    for r in csv.DictReader(open(path)):
        row = {k: (v if k in ('id', 'group') else (None if v in ('', 'None') else float(v))) for k, v in r.items()}
        row['e2_shape'] = row['e2_coarse'] + row['e2_mid'] + row['e2_fine']
        out.append(row)
    return out


def compare(folder: Path, ours: list, theirs: list, split: str, protocol: str, keys: tuple) -> dict:
    """Paired by photo and, within each run list, averaged over the listed runs; interval by resampling scenes."""
    def table(runs):
        per = [{r['id']: r for r in read_csv(folder / run / ('geometry_%s_%s.csv' % (split, protocol)))} for run in runs]
        ids = set.intersection(*(set(p) for p in per))
        return per, ids
    a, ida = table(ours)
    b, idb = table(theirs)
    ids = sorted(ida & idb)
    group = {i: a[0][i]['group'] for i in ids}
    out = {'photos': len(ids), 'scenes': len(set(group.values()))}
    rng = np.random.default_rng(0)
    scenes = sorted(set(group.values()))
    for key in keys:
        diff = {}
        for i in ids:
            va = [p[i][key] for p in a if p[i].get(key) is not None]
            vb = [p[i][key] for p in b if p[i].get(key) is not None]
            if va and vb:
                diff[i] = float(np.mean(va) - np.mean(vb))
        by = {s: [v for i, v in diff.items() if group[i] == s] for s in scenes}
        by = {s: float(np.mean(v)) for s, v in by.items() if v}
        vals = np.array(list(by.values()))
        if not len(vals):                                   # no photo has this measure (e.g. no depth jump in a real-room set)
            out[key] = None
            continue
        boot = [rng.choice(vals, len(vals)).mean() for _ in range(5000)]
        out[key] = {'mean_ours': float(np.mean([np.mean([p[i][key] for p in a if p[i].get(key) is not None]) for i in diff])),
                    'mean_theirs': float(np.mean([np.mean([p[i][key] for p in b if p[i].get(key) is not None]) for i in diff])),
                    'difference': float(vals.mean()), 'low': float(np.percentile(boot, 2.5)), 'high': float(np.percentile(boot, 97.5))}
    return out


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default='')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--compare', default='', help='runs (comma-separated) averaged as "ours"')
    ap.add_argument('--with', dest='theirs', default='', help='runs averaged as "theirs", with --compare')
    a = ap.parse_args(argv[1:])
    out = Path(a.out)
    if a.compare:
        keys = tuple('e2_' + k for k in BANDS) + ('e2_shape', 'absrel', 'absrel_si', 'size', 'absrel_si_boundary', 'absrel_si_smooth',
                                                  'edge_f1', 'cells20_absrel_si')
        result = {f'{split}/{protocol}': compare(out, a.compare.split(','), a.theirs.split(','), split, protocol, keys)
                  for split in ('arkit_dev', 'hypersim_dev') for protocol in ('U', 'K')}
        print(json.dumps(result, indent=1))
        return 0
    from research_reset.match.remote import camera
    device = bench.pick_device(None)
    summary_path = out / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for run in a.runs.split(','):
        model = camera.load_model(run, device)
        summary[run] = {}
        for split in ('arkit_dev', 'hypersim_dev'):
            rows = measure(model, split, device, a.limit)
            for protocol, got in rows.items():
                write_csv(out / run / ('geometry_%s_%s.csv' % (split, protocol)), got)
                summary[run]['%s/%s' % (split, protocol)] = summarise(got)
            print(run, split, {p: len(r) for p, r in rows.items()}, flush=True)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
