"""Reproduce the CPU PMCN-0 experiments from the repository root."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import time

import cv2
import numpy as np
import torch

from . import data, synthetic
from .features import normalize
from .models import GRID, Head, features, soft_labels, summarize_posterior

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
CACHE = RESULTS / 'cache'
SEEDS = (19, 61, 103)
EPOCHS = 36
METHODS = ('prior', 'global_rgb', 'native_rgb', 'geom_rgb', 'ruler', 'transport_reg',
           'pmcn', 'scalar', 'no_transport', 'spectral_only', 'shuffle', 'shuffle_metric',
           'mask_only', 'camera_only')
CONDITIONAL = ('base_raw', 'prior', 'baseline_only', 'recal', 'global_rgb', 'native_rgb', 'geom_rgb',
               'ruler', 'transport_reg', 'pmcn_residual', 'shuffle_residual', 'zero_residual',
               'scalar', 'no_transport')
RUNTIME_LIMIT = 700


def check_resources(deadline):
    if time.monotonic() > deadline:
        raise TimeoutError('Stage reached its wall-clock limit. Flushed output and cached features are retained.')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 2_000_000_000:
        raise MemoryError('CPU stage exceeded 2 GB peak RSS')
    check_resources.calls += 1
    if check_resources.calls % 16 == 1:
        report = subprocess.run(['memory_pressure', '-Q'], check=True, text=True, capture_output=True).stdout
        percentage = int(report.strip().split()[-1].rstrip('%'))
        if percentage < 25:
            raise MemoryError(f'System free memory dropped to {percentage}%')
        allocated = subprocess.run(['du', '-sk', str(HERE)], check=True, text=True, capture_output=True)
        if int(allocated.stdout.split()[0]) * 1024 > 750_000_000:
            raise OSError('PMCN cache reached the planned allocation ceiling')


check_resources.calls = 0


def save_json(path, obj):
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def bundle(records):
    return {key: np.stack([record[key] for record in records]) for key in records[0]}


def frequency_gauge(records, predicted):
    if predicted:
        gauge = records['baseline'][:, 0, None, None]
        for key in ('freq', 'scalar'):
            records[key] -= gauge
    return records


def prep_real(mode, perturb, deadline):
    rows = data.index()
    cache = CACHE / feature_digest()
    cache.mkdir(exist_ok=True, parents=True)
    save_json(RESULTS / 'split_manifest.json', {
        'rows': [asdict(row) for row in rows],
        'splits': [{'id': tag, 'train': [rows[i].sample_id for i in a],
                    'test': [rows[i].sample_id for i in b]} for tag, a, b in data.real_folds(rows)],
        'baseline_checkpoint_sha256': data.BASE_SHA, 'cache_variant': 'MoGe-2 ViT-L 1800 tokens U',
        'rgb_lock_salt': data.SALT})
    if perturb == 'clean':
        records = list(data.real_records(rows, mode, cache, deadline=deadline, guard=check_resources))
        return rows, frequency_gauge(bundle(records), mode == 'predicted')
    # Intervention testing uses the identical external test set; cache only those rows.
    subset = [i for i, row in enumerate(rows) if row.origin == 's9']
    records = list(data.real_records(rows, mode, cache, perturb, subset, deadline, check_resources))
    return [rows[i] for i in subset], frequency_gauge(bundle(records), mode == 'predicted')


def synthetic_record(scene, panel='seen'):
    rgb, gt, camera, given = synthetic.intervene(scene, panel, scene.seed)
    shape, _ = normalize(given)
    return data.record(rgb, gt, camera, shape, 'oracle')


def prep_synthetic(deadline):
    plan = {}
    records = []
    rows = []

    def add(tag, idx, value):
        plan.setdefault(tag, []).append(len(rows))
        rows.append(data.Row(f'{tag}-{idx}', tag, f'plane-{idx}', tag, idx, 'synthetic', '', tag))
        records.append(value)

    rng = np.random.default_rng(951)
    cache = CACHE / feature_digest() / 'synthetic.npz'
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        manifest = json.loads(cache.with_suffix('.json').read_text())
        with np.load(cache, allow_pickle=False) as obj:
            return [data.Row(**row) for row in manifest['rows']], {k: obj[k] for k in obj.files}, manifest['plan']
    for i in range(216):
        check_resources(deadline)
        value = synthetic.scene(rng, i)
        # Same observation can carry different labels. The scale-free subset
        # draws distance independently of the angular texture and class.
        panel = 'scale_free' if i % 7 == 0 else 'seen'
        add('train', i, synthetic_record(value, panel))
    for i in range(42):
        check_resources(deadline)
        value = synthetic.scene(rng, 1000 + i)
        for panel in synthetic.PANELS + ('scale_free',):
            add(panel, 1000 + i, synthetic_record(value, panel))
        ambig = replace(value, wavelength=2 * value.wavelength, distance=2 * value.distance)
        a, za, k = synthetic.render(value)
        b, zb, _ = synthetic.render(ambig)
        if not np.array_equal(a, b):
            raise AssertionError('Global scale transformation changed rendered RGB')
        qa, _ = normalize(za)
        qb, _ = normalize(zb)
        np.testing.assert_allclose(qa, qb, rtol=1e-6, atol=1e-6)
        observation = data.record(a, za, k, qa, 'oracle')
        alternative = dict(observation, y=np.float32(observation['y'] + np.log(2)))
        add('ambiguity_near', 1000 + i, observation)
        add('ambiguity_far', 1000 + i, alternative)
    output = bundle(records)
    with cache.open('wb') as stream:
        np.savez_compressed(stream, **output)
    save_json(cache.with_suffix('.json'), {'rows': [asdict(row) for row in rows], 'plan': plan})
    return rows, output, plan


def cluster_weights(rows, indices):
    strata = defaultdict(list)
    for i in indices:
        strata[rows[i].family].append(rows[i].group)
    group_counts = {family: len(set(values)) for family, values in strata.items()}
    frame_counts = {family: {g: values.count(g) for g in set(values)} for family, values in strata.items()}
    weights = np.asarray([1 / group_counts[rows[i].family] / frame_counts[rows[i].family][rows[i].group]
                          for i in indices], dtype=np.float32)
    return weights / weights.mean()


def shuffled_donors(rows, records, train, test):
    # Same dataset family, same membership, similar camera geometry, RGB and
    # shape summaries. A one-to-one assignment avoids donor overrepresentation.
    from scipy.optimize import linear_sum_assignment
    donor = np.arange(len(rows))
    camera = records['camera'][:, :3]
    context = np.c_[camera * 2, records['global_rgb'][:, ::4],
                    records['geom'][:, :, 1:].mean(axis=1), records['baseline'][:, 1::2] * .5]
    group = np.array([row.group for row in rows])
    family = np.array([row.family for row in rows])
    for split in (train, test):
        for fam in set(family[split]):
            ix = split[family[split] == fam]
            if len(ix) < 2:
                continue
            vals = context[ix]
            dist = np.linalg.norm(vals[:, None] - vals, axis=-1)
            dist += 20 * (group[ix, None] == group[ix])
            dist += 1e6 * np.eye(len(ix))
            lhs, rhs = linear_sum_assignment(dist)
            donor[ix[lhs]] = ix[rhs]
    return donor


def fits(method, rows, records, train, tests, seed, run_id, emit_curve, deadline, reference=None, clip=None):
    check_resources(deadline)
    torch.manual_seed(seed)
    test = np.concatenate(list(tests.values()))
    weights = cluster_weights(rows, train)
    y = records['y']
    # In oracle mode the proposal anchor is a scalar learned on training
    # scenes only. In predicted mode the y values already are corrections.
    predicted = run_id.startswith('predicted')
    offset = 0. if predicted else float(np.average(y[train], weights=weights))
    labels = soft_labels(y - offset)
    absolute_grid = GRID + offset
    overflow = (y < absolute_grid[0]) | (y > absolute_grid[-1])
    anchor = GRID if predicted else absolute_grid
    if method in ('prior', 'base_raw'):
        empirical = np.average(labels[train], weights=weights, axis=0) + 1e-4
        if method == 'base_raw':
            # Fixed calibrated-width baseline for comparable tail-bin scoring.
            # The raw point result uses exactly zero correction.
            sigma = max(.13, float(np.sqrt(np.average(y[train] ** 2, weights=weights))))
            empirical = np.exp(-.5 * (GRID / sigma) ** 2) + 1e-6
        probability = np.tile(empirical / empirical.sum(), (len(rows), 1))
        logits = torch.from_numpy(np.log(probability).astype(np.float32))
        model = None
    else:
        donor = np.arange(len(rows))
        if method in ('shuffle', 'shuffle_residual', 'shuffle_metric'):
            # Donors for each evaluation panel are independent of other panels.
            donor = shuffled_donors(rows, records, train, test)
            for panel in tests.values():
                donor[panel] = shuffled_donors(rows, records, train, panel)[panel]
        patch, context, observed = features(records, method, donor)
        if method == 'baseline_only':
            context[:, :48] = 0.
        target = torch.tensor(labels)
        sample_weight = torch.tensor(weights)
        model = Head(method, anchor, clip=clip)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.0003)
        rng = np.random.default_rng(seed)
        reference = reference.detach() if reference is not None else None

        def predict(ix):
            return model(patch[ix], context[ix], observed[ix], reference[ix] if reference is not None else None)

        for epoch in range(1, EPOCHS + 1):
            for ids in np.array_split(rng.permutation(len(train)), int(np.ceil(len(train) / 40))):
                ix = train[ids]
                optimizer.zero_grad(set_to_none=True)
                loss = -(target[ix] * predict(ix).log_softmax(-1)).sum(-1)
                loss = (loss * sample_weight[ids]).mean()
                loss.backward()
                optimizer.step()
            scheduler.step()
            if epoch in (1, 3, 6, 12, 24, EPOCHS):
                with torch.no_grad():
                    for split, indices, importance in (
                        ('train', train, weights), ('held', test, cluster_weights(rows, test))):
                        prob = predict(indices).softmax(-1).numpy()
                        stats = summarize_posterior(prob, labels[indices], absolute_grid, y[indices],
                                                    records['dense_residual'][indices], overflow[indices])
                        emit_curve(dict(run=run_id, model=method, seed=seed, epoch=epoch, split=split,
                                        nll=float(np.average(stats['nll'], weights=importance)),
                                        absrel=float(np.average(stats['absrel'], weights=importance))))
        with torch.no_grad():
            logits = torch.cat([predict(indices) for indices in np.array_split(np.arange(len(rows)),
                                                                                int(np.ceil(len(rows) / 64)))])
    probability = logits.softmax(-1).numpy()
    if method == 'base_raw':
        probability = np.broadcast_to(probability[0], probability.shape)
    params = 0 if model is None else sum(x.numel() for x in model.parameters())
    result = {}
    for panel, indices in tests.items():
        result[panel] = summarize_posterior(probability[indices], labels[indices], absolute_grid, y[indices],
                                            records['dense_residual'][indices], overflow[indices])
        if method == 'base_raw':
            result[panel]['estimate'][:] = 0
            result[panel]['absrel'] = np.abs(np.expm1(-y[indices, None] - records['dense_residual'][indices])).mean(1)
            result[panel]['abs_log'] = np.abs(y[indices])
            result[panel]['signed_log'] = -y[indices]
    return result, logits, params, model


def source_digest():
    digest = sha256()
    for path in sorted(HERE.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def feature_digest():
    """Feature records survive head-only changes."""
    digest = sha256()
    for name in ('data.py', 'features.py', 'geometry.py', 'synthetic.py'):
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()[:16]


def run(mode, deadline, refine=False):
    work_id = source_digest()
    started = time.monotonic()
    if mode == 'synthetic':
        save_json(RESULTS / 'operator_audit.json', synthetic.physical_operator_audit())
        rows, records, plan = prep_synthetic(deadline)
        train = np.asarray(plan.pop('train'))
        folds = [('planes', train, {key: np.asarray(val) for key, val in plan.items()})]
        methods = tuple(m for m in METHODS if m not in ('mask_only', 'camera_only', 'shuffle_metric'))
    else:
        rows, records = prep_real(mode, 'clean', deadline)
        folds = [(key, train, {'clean': test}) for key, train, test in data.real_folds(rows)]
        methods = METHODS if mode == 'oracle' else CONDITIONAL
        if mode == 'oracle':
            perturbations = ('mask', 'focal', 'flatten', 'frontoparallel')
        else:
            perturbations = ('focal', 'flatten')
        for name in perturbations:
            extra_rows, extra = prep_real(mode, name, deadline)
            start = len(rows)
            rows.extend(extra_rows)
            for col in records:
                records[col] = np.concatenate((records[col], extra[col]), axis=0)
            folds[-1][2][name] = np.arange(start, len(rows))
    seeds = SEEDS
    name = mode + ('_robust' if refine else '')
    if refine:
        # Refined branch is locked to two arms and no early stopping.
        methods = ('pmcn',) if mode != 'predicted' else ('recal', 'pmcn_residual')
    fields = ('run', 'panel', 'model', 'seed', 'sample_id', 'group', 'family', 'domain', 'params',
              'pixels', 'gt_pixels', 'target', 'baseline_scale', 'fallback', 'absrel', 'abs_log',
              'signed_log', 'nll', 'coverage', 'width', 'overflow', 'estimate')
    with (RESULTS / f'{name}_per_image.csv').open('w') as images, (RESULTS / f'{name}_curves.csv').open('w') as timeline:
        out = csv.DictWriter(images, fieldnames=fields)
        out.writeheader()
        curve = csv.DictWriter(timeline, fieldnames=('run', 'model', 'seed', 'epoch', 'split', 'nll', 'absrel'))
        curve.writeheader()
        for split, train, tests in folds:
            run_id = f'{mode}-{split}'
            print(f'{name} {split}: train={len(train)} held={ {tag: len(ix) for tag, ix in tests.items()} }',
                  flush=True)
            train = np.asarray(train)
            for seed in seeds:
                reference = None
                for method in methods:
                    tic = time.monotonic()
                    values, logits, params, model = fits(method, rows, records, train, tests, seed, run_id,
                                                         curve.writerow, deadline,
                                                         reference if method.endswith('_residual') else None,
                                                         1.25 if refine else None)
                    if method == 'recal':
                        reference = logits
                    for panel, ix in tests.items():
                        fields_by_sample = values[panel]
                        for j, i in enumerate(ix):
                            row = rows[i]
                            numeric = {key: float(fields_by_sample[key][j]) for key in
                                       ('absrel', 'abs_log', 'signed_log', 'nll', 'coverage', 'width',
                                        'overflow', 'estimate')}
                            out.writerow(dict(numeric, run=run_id, panel=panel, model=method, seed=seed,
                                              sample_id=row.sample_id, family=row.family, domain=row.domain,
                                              group=row.group, params=params, pixels=int(records['pixels'][i]),
                                              gt_pixels=int(records['gt_pixels'][i]), target=float(records['y'][i]),
                                              baseline_scale=float(records['baseline'][i, 0]),
                                              fallback=float(records['support'][i, -2])))
                    if split in ('external', 'planes') and seed == seeds[0] and model is not None:
                        torch.save(model.state_dict(), RESULTS / f'{name}-{method}-seed{seed}.pt')
                    images.flush()
                    timeline.flush()
                    print(f'{run_id} seed={seed} {method} params={params} {time.monotonic()-tic:.2f}s', flush=True)
    save_json(RESULTS / f'{name}_run.json', dict(
        source_digest=work_id, backend='cpu', seed=list(seeds), epochs=EPOCHS, batch_max=40,
        lr=.004, lr_final=.0003, weight_decay=.01, torch=torch.__version__, opencv=cv2.__version__,
        seconds=time.monotonic() - started, max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        grid=GRID.tolist(), methods=list(methods), stop_budget_s=RUNTIME_LIMIT,
        download_bytes=0, output_scope=str(HERE.relative_to(data.ROOT)),
    ))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('synthetic', 'oracle', 'predicted'))
    parser.add_argument('--refine', action='store_true')
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    run(args.mode, time.monotonic() + RUNTIME_LIMIT, refine=args.refine)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
