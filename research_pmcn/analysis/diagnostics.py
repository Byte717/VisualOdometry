"""Frozen-CLS conditional check and held-out calibration/resampling diagnostics."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from research_pmcn import data, features, geometry, models, run


def cls_context(rows):
    vectors = {}
    for domain in sorted({row.domain for row in rows}):
        with np.load(data.CACHE / f'features_A.vitl_{domain}.npz', allow_pickle=False) as obj:
            vectors.update(zip(obj['keys'], obj['cls']))
    return np.stack([vectors[row.sample_id] for row in rows]).astype(np.float64)


def populate_pca(cls, train):
    mean = cls[train].mean(axis=0)
    _, _, vh = np.linalg.svd(cls[train] - mean, full_matrices=False)
    projected = np.einsum('ij,kj->ik', cls - mean, vh[:48])
    if not np.isfinite(projected).all():
        raise ArithmeticError('Nonfinite frozen-CLS projection')
    scale = np.maximum(1., projected[train].std(axis=0))
    return np.asarray(.5 + np.clip(projected / scale, -5, 5) / 3., dtype=np.float32)


def save_per_image(out, rows, records, panels, values, mode, method, seed, params):
    for panel, ix in panels.items():
        for j, i in enumerate(ix):
            row = rows[i]
            stats = {key: float(arr[j]) for key, arr in values[panel].items()}
            out.writerow(dict(mode=mode, panel=panel, model=method, seed=seed, id=row.sample_id,
                              group=row.group, family=row.family, pixels=int(records['pixels'][i]),
                              params=params, **stats))


FIELDS = ('mode', 'panel', 'model', 'seed', 'id', 'group', 'family', 'pixels', 'params') + (
    'absrel', 'abs_log', 'signed_log', 'nll', 'coverage', 'width', 'overflow', 'estimate')


def cls_experiment(deadline):
    rows, records = run.prep_real('predicted', 'clean', deadline)
    internal = slice(0, 191)
    cls = cls_context(rows[internal])
    out_path = run.RESULTS / 'cls_conditional_per_image.csv'
    with out_path.open('w') as stream:
        out = csv.DictWriter(stream, fieldnames=FIELDS)
        out.writeheader()
        for fold, train, test in data.real_folds(rows):
            if fold == 'external':
                continue
            train_id = f'predicted-{fold}-cls'
            print(train_id, flush=True)
            records['global_rgb'][internal] = populate_pca(cls, train)
            for seed in run.SEEDS:
                reference = None
                for method in ('recal', 'pmcn_residual', 'shuffle_residual'):
                    arms = {'clean': test}
                    results, lf, params, _ = run.fits(method, rows, records, train, arms, seed, train_id,
                                                      lambda _: None, deadline, reference)
                    if method == 'recal':
                        reference = lf
                    save_per_image(out, rows, records, arms, results, train_id, method, seed, params)
                stream.flush()


def load_head(mode, method, records, anchor, reference=None):
    start = models.GRID if mode == 'predicted' else anchor
    net = models.Head(method, start)
    weights = run.RESULTS / f'{mode}-{method}-seed{run.SEEDS[0]}.pt'
    net.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
    if not np.allclose(net.phase_grid.numpy(), start):
        raise ValueError('Stored phase grid does not match replay')
    net.eval()
    batch = models.features(records, method, np.arange(len(records['y'])))
    with torch.inference_mode():
        logits = net(*batch, reference)
        params = sum(parameter.numel() for parameter in net.parameters())
        return logits.softmax(-1).numpy(), logits, params


def resized_records(rows, clean, deadline):
    cohort = data.V5Cohort()
    records = []
    for i, row in enumerate(rows):
        run.check_resources(deadline)
        rgb, gt, camera, prior = data.load(row, cohort)
        features_by_scale = []
        for mode in ('oracle', 'predicted'):
            normalized, _ = features.normalize(gt if mode == 'oracle' else prior)
            h, w = gt.shape
            W, H = round(.67 * w), round(.67 * h)
            rgb_small = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
            small_shape = cv2.resize(normalized, (W, H), interpolation=cv2.INTER_NEAREST_EXACT)
            small_camera = geometry.resize_camera(camera, (W / w, H / h))
            obs = features.extract(rgb_small, small_shape, small_camera)
            common = {key: val[i] for key, val in clean[mode].items()}
            obs.pop('support')
            common.update(obs)
            if mode == 'predicted':
                for key in ('freq', 'scalar'):
                    common[key] -= common['baseline'][0]
            features_by_scale.append(common)
        records.append(features_by_scale)
    return {mode: run.bundle([r[i] for r in records]) for i, mode in enumerate(('oracle', 'predicted'))}


def resample_experiment(deadline):
    source = {}
    source_rows = None
    anchors = {}
    for mode in ('oracle', 'predicted'):
        rows, records = run.prep_real(mode, 'clean', deadline)
        _, train, ids = list(data.real_folds(rows))[-1]
        source_rows = [rows[i] for i in ids]
        source[mode] = {key: value[ids] for key, value in records.items()}
        weight = run.cluster_weights(rows, train)
        anchors[mode] = models.GRID + (0 if mode == 'predicted' else
                                       np.average(records['y'][train], weights=weight))
    interventions = {'clean': source, 'resize': resized_records(source_rows, source, deadline)}
    out_path = run.RESULTS / 'external_resampling_per_image.csv'
    with out_path.open('w') as stream:
        out = csv.DictWriter(stream, fieldnames=FIELDS)
        out.writeheader()
        for panel, data_bundle in interventions.items():
            for mode, records in data_bundle.items():
                anchor = anchors[mode]
                y = records['y']
                labels = models.soft_labels(y - anchor[len(anchor) // 2])
                overflow = (y < anchor[0]) | (y > anchor[-1])
                methods = ('geom_rgb', 'ruler', 'pmcn', 'no_transport') if mode == 'oracle' else (
                    'recal', 'ruler', 'pmcn_residual')
                reference = None
                for method in methods:
                    probs, logits, params = load_head(mode, method, records, anchor,
                                                      reference if method.endswith('_residual') else None)
                    if method == 'recal':
                        reference = logits
                    values = models.summarize_posterior(probs, labels, anchor, y, records['dense_residual'], overflow)
                    save_per_image(out, source_rows, records, {panel: np.arange(len(y))}, {panel: values},
                                   mode, method, run.SEEDS[0], params)
        stream.flush()


def mixture_experiment(deadline):
    rows, records, plan = run.prep_synthetic(deadline)
    train = np.asarray(plan.pop('train'))
    weight = run.cluster_weights(rows, train)
    anchor = models.GRID + np.average(records['y'][train], weights=weight)
    labels = models.soft_labels(records['y'] - anchor[len(anchor) // 2])
    prior = np.average(labels[train], weights=weight, axis=0) + 1e-4
    prior = prior / prior.sum()
    test = {key: np.asarray(ids) for key, ids in plan.items()}
    probs, _, params = load_head('synthetic', 'pmcn', records, anchor)
    out_path = run.RESULTS / 'prior_mixture_per_image.csv'
    with out_path.open('w') as stream:
        out = csv.DictWriter(stream, fieldnames=FIELDS)
        out.writeheader()
        for method, amount in (('pmcn', 0.), ('pmcn_mix20', .2)):
            posterior = (1 - amount) * probs + amount * prior[None]
            values = {}
            for panel, ids in test.items():
                y = records['y'][ids]
                overflow = (y < anchor[0]) | (y > anchor[-1])
                values[panel] = models.summarize_posterior(posterior[ids], labels[ids], anchor,
                                                           y, records['dense_residual'][ids], overflow)
            save_per_image(out, rows, records, test, values, 'synthetic', method, run.SEEDS[0], params)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic', choices=('cls', 'resample', 'mixture'))
    cfg = parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    functions = {'cls': cls_experiment, 'resample': resample_experiment, 'mixture': mixture_experiment}
    started = time.monotonic()
    functions[cfg.diagnostic](started + 400)
    run.save_json(run.RESULTS / f'diagnostic_{cfg.diagnostic}.json',
                  dict(cpu=True, main_source=run.source_digest(),
                       analysis_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                       elapsed_s=time.monotonic() - started))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
