"""CPU diagnostics and group-disjoint spatial residual probes on the unlocked archive."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy import linalg, ndimage
import torch

from research_reset.evaluation.metrics import optimal_log_scale
from depthModelMax.v2.metrics import boundary_metrics
from . import data


H, W = data.GRID
N = H * W
YC, XC = np.mgrid[:H, :W]
XY = np.stack(((XC.ravel()+.5)/W, (YC.ravel()+.5)/H), 1)
WIDE = np.linalg.norm(XY[:, None] - XY[None, :], axis=-1) >= .5
PA, PB = np.nonzero(np.triu(WIDE, 1))
ARCHIVE_MODELS = {
    'vitl': 'A.vitl', 'vitb': 'A.vitb', 'historical_ft': 'vitl.decoder.w0411',
}
LOG_EDGES = (.0, 2., 5., 10., 20., 40., 80., np.inf)


def down(a):
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA).reshape(N, -1)


def inpaint_log(p):
    valid = np.isfinite(p) & (p > 0)
    if not valid.any():
        raise ValueError('Empty map')
    indices = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return np.log(p[tuple(indices)])


@dataclass
class Sample:
    id: str
    domain: str
    family: str
    scene: str
    gt: np.ndarray
    pred: dict
    maps: dict
    pick: np.ndarray
    hw: tuple
    valid: np.ndarray
    cell: np.ndarray
    inputs: dict
    target: np.ndarray
    supervised: np.ndarray
    raw_support: dict


def centre(a):
    return a - a.mean(axis=0, keepdims=True)


def inputs_from_maps(maps, feature_path):
    base = inpaint_log(maps['vitl'])
    other = inpaint_log(maps['vitb'])
    z = down(base)
    centred = centre(z)
    lo, hi = np.quantile(z, [.1, .9])
    smooth = ndimage.gaussian_filter(z.reshape(H, W), 1.).reshape(N, 1)
    depth = np.column_stack((z, centred, centred**2, np.maximum(z-lo, 0.), np.maximum(z-hi, 0.)))
    local = down(ndimage.generic_gradient_magnitude(base, ndimage.sobel)) / 8.
    geo = np.column_stack((depth, XY, XY**2, XY[:, 0]*XY[:, 1], z-smooth, local))
    rgb = maps['rgb'].astype(np.float32)/255
    lum = rgb @ np.array([.299, .587, .114], dtype=np.float32)
    colour = down(rgb)
    texture = down(ndimage.gaussian_gradient_magnitude(lum, 1.))
    rgb_features = np.column_stack((colour, colour-down(ndimage.gaussian_filter(rgb, (4, 4, 0))), texture))
    disag = down(other) - z
    features = {'depth': depth, 'geometry': geo, 'rgb': np.column_stack((geo, rgb_features)),
                'disagreement': np.column_stack((geo, disag, abs(disag), down(abs(other-base))))}
    if feature_path.exists():
        with np.load(feature_path, allow_pickle=False) as f:
            enc, context = (f[key].reshape(N, -1) for key in ('local', 'context'))
        features['tokens'] = np.column_stack((geo, enc))
        features['multiscale'] = np.column_stack((geo, enc, enc-context))
        features['all'] = np.column_stack((features['disagreement'], rgb_features, enc, enc-context))
    return {key: centre(v).astype(np.float32) for key, v in features.items()}, z[:, 0]


def read_samples(rows, directory=data.D001, require_features=False):
    records = data.archive_records(directory, rows)
    samples = []
    for sid, original in rows.items():
        if sid not in records:
            continue
        row = records[sid]
        with np.load(directory / 'samples' / f'{sid}.npz', allow_pickle=False) as sample:
            gt = sample['gt'].astype(np.float64)
            pick = sample['pick']
            pred = {model: sample[f'{name}|unknown|final'].astype(np.float64)
                    for model, name in ARCHIVE_MODELS.items()}
            pred.update({f'{model}_K': sample[f'{name}|known|final'].astype(np.float64)
                         for model, name in ARCHIVE_MODELS.items() if f'{name}|known|final' in sample.files})
        with np.load(directory / 'maps' / f'{sid}.npz', allow_pickle=False) as f:
            maps = {model: f[name].astype(np.float32) for model, name in ARCHIVE_MODELS.items()}
            maps.update(gt=f['gt'].astype(np.float32), rgb=f['rgb'])
        pred['committee'] = np.sqrt(np.maximum(0, pred['vitl'])*np.maximum(0, pred['vitb']))
        maps['committee'] = np.sqrt(np.maximum(0, maps['vitl'])*np.maximum(0, maps['vitb']))
        # K/U comparison is performed on this same intersection when both exist.
        valid_gt = np.isfinite(gt) & (gt > 0)
        valid = valid_gt.copy()
        support = {}
        for name, p in pred.items():
            mask = np.isfinite(p) & (p > 0) & valid_gt
            support[name] = int(mask.sum())/int(valid_gt.sum())
            valid &= mask
        if valid.sum() < 64:
            raise ValueError(f'Insufficient common support: {sid}')
        path = data.SCRATCH / 'features' / f'{sid}.npz'
        if require_features and not path.exists():
            raise FileNotFoundError(path)
        features, z = inputs_from_maps(maps, path)
        y, x = np.divmod(pick, row['hw'][1])
        cell = (y*H//row['hw'][0])*W+x*W//row['hw'][1]
        res = np.zeros(N, dtype=np.float32)
        enough = np.bincount(cell[valid], minlength=N) >= 24
        for i in np.flatnonzero(enough):
            select = valid & (cell == i)
            res[i] = np.median(np.log(gt[select]/pred['vitl'][select]))
        res[enough] -= res[enough].mean()
        features['base_cell_log'] = z
        samples.append(Sample(sid, original['domain'], original['family'], original['scene'], gt, pred,
                              maps, pick, tuple(row['hw']), valid, cell, features, res, enough, support))
    return samples


def up_at(samples, shape, pick):
    y, x = np.divmod(pick, shape[1])
    return ndimage.map_coordinates(samples.reshape(H, W),
                                   [(y+.5)*H/shape[0]-.5, (x+.5)*W/shape[1]-.5],
                                   order=1, mode='nearest', prefilter=False)


def ratio_error(p, g, cells):
    counts = np.bincount(cells, minlength=N)
    safe = counts.clip(1)
    lp = np.bincount(cells, weights=np.log(p), minlength=N)/safe
    lg = np.bincount(cells, weights=np.log(g), minlength=N)/safe
    good = (counts[PA] >= 24) & (counts[PB] >= 24)
    if not good.any():
        return None, None, 0
    p_gap, g_gap = (a[PA[good]]-a[PB[good]] for a in (lp, lg))
    ordered = abs(g_gap) > .1
    wrong = float(np.mean(p_gap[ordered]*g_gap[ordered] <= 0)) if ordered.any() else None
    return float(np.mean(abs(p_gap-g_gap))), wrong, int(good.sum())


def edge_f1(pred, gt):
    valid = (gt > 0) & np.isfinite(gt) & np.isfinite(pred) & (pred > 0)
    if valid.mean() < .4:
        return None
    p, g = (torch.from_numpy(np.where(valid, a, 1.).astype(np.float32))[None] for a in (pred, gt))
    b = boundary_metrics(p, g, torch.from_numpy(valid)[None])
    return b[0]['edge_f1'] if b else None


def score(sample, arm, pred, map_pred=None, split='archive', seed=0, support=None):
    p, g = pred[sample.valid], sample.gt[sample.valid]
    if not np.all(np.isfinite(p) & (p > 0)):
        raise ArithmeticError(f'{sample.id}: invalid prediction for {arm}')
    ratio = p/g
    log_error = np.log(ratio)
    med = np.median(log_error)
    pair, order, n_pairs = ratio_error(p, g, sample.cell[sample.valid])
    return dict(id=sample.id, domain=sample.domain, scene=sample.scene, arm=arm, split=split,
                seed=seed, n=int(p.size), n_pairs=n_pairs, absrel=float(np.mean(abs(ratio-1))),
                rmse=float(np.sqrt(np.mean((p-g)**2))), delta1=float(np.mean(abs(log_error)<np.log(1.25))),
                aligned=float(np.mean(abs(ratio*np.exp(-med)-1))),
                optimum=float(np.mean(abs(ratio*np.exp(optimal_log_scale(p, g))-1))),
                log_scale=float(med), pair=pair, order=order,
                boundary=None if map_pred is None else edge_f1(map_pred, sample.maps['gt']),
                coverage=sample.raw_support.get(arm, sample.raw_support.get('vitl')) if support is None else support)


def correction_score(s, arm, correction, split, seed=0):
    correction = centre(correction)
    p = s.pred['vitl']*np.exp(up_at(correction, s.hw, s.pick))
    m = s.maps['vitl']*np.exp(cv2.resize(correction.reshape(H, W), s.maps['vitl'].shape[::-1]))
    return score(s, arm, p, m, split, seed)


def archive_eval(samples, parallel_samples):
    scores = []
    band_rows = []
    for sample in samples:
        for name, p in sample.pred.items():
            scores.append(score(sample, name, p, sample.maps.get(name)))
        ratio = sample.pred['vitl'][sample.valid]/sample.gt[sample.valid]
        z = sample.gt[sample.valid]
        logratio = np.log(ratio)
        logratio -= np.median(logratio)
        for lo, hi in zip(LOG_EDGES, LOG_EDGES[1:]):
            mask = (z >= lo) & (z < hi)
            if mask.any():
                band_rows.append(dict(id=sample.id, domain=sample.domain, scene=sample.scene,
                                      lower=lo, upper=None if not np.isfinite(hi) else hi,
                                      count=int(mask.sum()), log_error=float(logratio[mask].mean())))
        if sample.id in parallel_samples:
            other = parallel_samples[sample.id]
            if not np.array_equal(sample.pick,other.pick) or not np.array_equal(sample.gt,other.gt):
                raise ValueError(f'Resolution pair mismatch: {sample.id}')
            if not np.array_equal(sample.valid, other.valid):
                raise ValueError(f'Resolution support mismatch: {sample.id}')
            for name, s in [('L1800', sample), ('L3600', other)]:
                scores.append(score(s, name, s.pred['vitl'], s.maps['vitl'], 'resolution'))
            p = sample.pred['vitl']
            q = other.pred['vitl']
            # Oracle at matched sample positions; never a deployable ensemble.
            g = sample.gt
            choice = np.abs(p-g) <= np.abs(q-g)
            scores.append(score(sample, 'token_pixel_oracle', np.where(choice,p,q), split='resolution'))
    return scores, band_rows


def partitions(samples):
    rows = {s.id: {'scene':s.scene, 'domain':s.domain} for s in samples}
    scene_folds = data.folds(rows)
    for index in range(3):
        yield 'scene', str(index), np.array([scene_folds[s.id] == index for s in samples])
    for family in sorted({s.family for s in samples}):
        yield 'lodo', family, np.array([s.family == family for s in samples])


def train_weights(samples):
    by_scene = Counter((s.domain, s.scene) for s in samples)
    by_domain = Counter(d for d, _ in by_scene)
    return np.array([1/(by_domain[s.domain]*by_scene[s.domain,s.scene]) for s in samples])


def fit_ridge(xs, ys, weight, alpha=.03):
    weight = weight/weight.sum()
    sd = np.sqrt(np.sum(weight[:,None]*xs**2,axis=0)).clip(.02)
    x = xs/sd
    wx = x*weight[:,None]
    gram = np.einsum('ni,nj->ij',wx,x,optimize=False)
    xy = np.einsum('ni,n->i',wx,ys,optimize=False)
    return linalg.solve(gram + alpha*np.eye(x.shape[1]),xy,assume_a='pos')/sd


def probes(samples):
    names = sorted(set.intersection(*(set(s.inputs) for s in samples)) - {'base_cell_log'})
    outputs = []
    for split, _, held in partitions(samples):
        train = [s for s, flag in zip(samples, held) if not flag and s.supervised.any()]
        test = [s for s, flag in zip(samples, held) if flag]
        weights = train_weights(train)
        y = np.concatenate([s.target[s.supervised] for s in train])
        w = np.concatenate([np.full(s.supervised.sum(),v/s.supervised.sum()) for s,v in zip(train,weights)])
        for s in test:
            outputs.append(score(s,'vitl',s.pred['vitl'],s.maps['vitl'],split))
        for name in names:
            xs = np.concatenate([s.inputs[name][s.supervised] for s in train])
            coef = fit_ridge(xs,y,w)
            for s in test:
                correction = np.einsum('ni,i->n',s.inputs[name],coef,optimize=False)
                outputs.append(correction_score(s, name, correction, split))
    return outputs


FIELDS = ('absrel','aligned','optimum','rmse','delta1','pair','order','boundary','coverage','log_scale')


def grouprows(rows, field):
    pool = defaultdict(list)
    for r in rows:
        if r[field] is not None:
            pool[r['domain'],r['scene']].append(r[field])
    return {key:np.mean(values) for key,values in pool.items()}


def mean_domains(groups):
    out = defaultdict(list)
    for (domain,_), v in groups.items():
        out[domain].append(v)
    return {d:float(np.mean(a)) for d,a in sorted(out.items())}


def overall(values, field):
    if not values:
        return None
    if field in ('absrel','aligned','optimum','rmse','pair') and min(values) > 0:
        return float(np.exp(np.log(values).mean()))
    return float(np.mean(values))


def summary(rows, refs):
    pool = defaultdict(list)
    for r in rows:
        pool[r['split'],r['arm']].append(r)
    table, contrasts = [], []
    for (split, arm), arm_rows in sorted(pool.items()):
        value = {'split':split, 'arm':arm, 'images':len({r['id'] for r in arm_rows})}
        for field in FIELDS:
            by_domain = mean_domains(grouprows(arm_rows,field))
            value[field] = overall(list(by_domain.values()),field)
            value[field+'_domains'] = by_domain
        value['groups'] = len({(r['domain'],r['scene']) for r in arm_rows})
        table.append(value)
        for reference in refs:
            if reference == arm or (split,reference) not in pool:
                continue
            for field in ('absrel','aligned','pair','order','boundary'):
                a, b = (grouprows(rr,field) for rr in (arm_rows,pool[split,reference]))
                domains = defaultdict(list)
                for i in sorted(a.keys() & b.keys()):
                    domains[i[0]].append((a[i],b[i]))
                if not domains:
                    continue
                rng = np.random.default_rng(data.SEED)
                endpoints, samples = [], []
                for v in domains.values():
                    x = np.asarray(v)
                    endpoints.append(x.mean(axis=0))
                    samples.append(x[rng.integers(len(x),size=(2000,len(x)))].mean(axis=1))
                endpoints = np.array(endpoints)
                samples = np.array(samples)
                if field in ('absrel','aligned','pair') and min(endpoints.ravel()) > 0:
                    ratio = endpoints.prod(axis=0)**(1/len(endpoints))
                    sims = np.exp(np.log(samples.clip(1e-12)).mean(axis=0))
                    diff = 100*(1-ratio[0]/ratio[1])
                    boot = 100*(1-sims[:,0]/sims[:,1])
                else:
                    sign = 1 if field == 'boundary' else -1
                    diff = 100*sign*(endpoints[:,0]-endpoints[:,1]).mean()
                    boot = 100*sign*(samples[:,:,0]-samples[:,:,1]).mean(axis=0)
                contrasts.append(dict(split=split,arm=arm,ref=reference,field=field,gain=float(diff),
                                      ci=np.quantile(boot,[.025,.975]).tolist(), domains=len(domains)))
    return {'table':table, 'contrasts':contrasts}


def csv_rows(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('archive','probes'))
    parser.add_argument('--output', type=Path, default=data.HERE / 'results')
    args = parser.parse_args(argv[1:])
    start = time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows, excluded = data.cohort()
    data.SCRATCH.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    data.save_json(args.output/'cohort.json', {'eligible':list(rows), 'excluded':excluded,'scene_folds':data.folds(rows)})
    samples = read_samples(rows, require_features=args.stage=='probes')
    if args.stage == 'archive':
        high = {s.id:s for s in read_samples(rows, data.D004)}
        scores, bands = archive_eval(samples, high)
        csv_rows(args.output/'depth_bands.csv',bands)
        refs = ('vitl','L1800')
    else:
        scores = probes(samples)
        refs = ('vitl','depth','geometry')
    csv_rows(args.output/f'{args.stage}_per_image.csv', scores)
    data.save_json(args.output/f'{args.stage}.json', summary(scores,refs))
    print(json.dumps({'stage':args.stage, 'rows':len(scores), 'wall_s':time.monotonic()-start}), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
