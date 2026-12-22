"""Sequential CPU discovery queue using stable archived monocular predictions."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from research_pmcn import data
from research_pmcn.geometry import resize_camera
from .geometry import aligned_log, align_gauge, edge_strength, floor_plane, guided_patch, positive, sample

HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'
NATIVE = 'A.vitl|unknown|final'
DONOR = 'A.vitb|unknown|final'
PIXELS = 8192
ENDS = 256
STAGES = ('H01', 'H02', 'H03')
ARM1 = ('baseline', 'rgb_constant', 'plane_no_rgb', 'plane_unchecked', 'plane_rgb')
ARM2 = ('baseline', 'geomean', 'log_shape', 'inverse_shape', 'log_adaptive', 'inverse_adaptive')
ARM3 = ('baseline', 'fixed_20pct_up', 'height_abstain', 'height_full')
SANITY = (os.path.basename(os.environ.get('VIRTUAL_ENV', '')) == 'globalEnv')


def save(path, obj):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def source_digest():
    digest = sha256()
    for path in ('geometry.py', 'run.py'):
        digest.update((HERE / path).read_bytes())
    return digest.hexdigest()[:16]


def check(deadline):
    if time.monotonic() > deadline:
        raise TimeoutError('Current queue reached its time allowance')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 2_000_000_000:
        raise MemoryError('Current queue reached 2 GB process RSS')
    report = subprocess.run(['memory_pressure', '-Q'], capture_output=True, check=True, text=True)
    if int(report.stdout.strip().split()[-1].strip('%')) < 25:
        raise MemoryError('System free memory below 25%')
    if shutil.disk_usage(HERE).free < 2_000_000_000:
        raise OSError('Insufficient free disk space')


def input_records(row, cohort):
    if row.origin == 'v5':
        g = cohort.load(row.domain, row.index)
        rgb, camera, gt_shape = g.rgb, g.K, g.depth.shape
        with np.load(data.CACHE / 'maps' / f'{row.sample_id}.npz', allow_pickle=False) as f:
            a, b = f['A.vitl'].astype(np.float32), f['A.vitb'].astype(np.float32)
        with np.load(data.CACHE / 'samples' / f'{row.sample_id}.npz', allow_pickle=False) as f:
            gt, pick, p, q = f['gt'], f['pick'], f[NATIVE], f[DONOR]
        if sha256(rgb.tobytes()).hexdigest() != row.rgb_sha:
            raise ValueError(f'Unexpected RGB digest: {row.sample_id}')
        expected = g.depth.ravel()[pick]
        np.testing.assert_allclose(gt, expected, atol=1e-5, rtol=1e-5)
    else:
        rgb, gt_full, camera, _ = data.load(row, cohort)
        gt_shape = gt_full.shape
        a_path = data.S9 / 'external_outputs' / f'{row.sample_id}_vitl.npz'
        b_path = data.S9 / 'external_outputs' / f'{row.sample_id}_vitb.npz'
        with np.load(a_path, allow_pickle=False) as obj:
            a = obj['U1800']
        with np.load(b_path, allow_pickle=False) as obj:
            b = obj['U1800']
            if str(obj['image_sha']) != row.rgb_sha or not str(obj['digest']).startswith('16b8110e86d5dc5a'):
                raise ValueError(f'Unexpected donor digest: {row.sample_id}')
        candidates = np.flatnonzero(positive(gt_full))
        pick = candidates[np.linspace(0, len(candidates) - 1, min(PIXELS, len(candidates))).round().astype(int)]
        v, u = np.unravel_index(pick, gt_shape)
        p, q = from_map(a, u, v, gt_shape), from_map(b, u, v, gt_shape)
        gt = gt_full.ravel()[pick]
    gt_input = len(pick)
    supported = positive(p) & positive(q) & positive(gt)
    if not supported.any():
        raise ValueError(f'No paired model support for {row.sample_id}')
    p, q, gt, pick = p[supported], q[supported], gt[supported], pick[supported]
    if b.shape != a.shape:
        b = cv2.resize(b, a.shape[::-1], interpolation=cv2.INTER_LINEAR)
    y, x = np.unravel_index(pick, gt_shape)
    return rgb, camera, a, b, gt, pick, x, y, p, q, gt_input


def from_map(depth, x, y, shape):
    h, w = depth.shape
    return sample(depth, (x + .5) * w / shape[1] - .5, (y + .5) * h / shape[0] - .5)


def donor_features(a, b, x, y, shape, p, q, kind):
    gauge = align_gauge(a, b, kind)
    logged = aligned_log(q, gauge)
    diff = (logged - np.log(p)).clip(-.8, .8) if logged is not None else np.zeros_like(p)
    base_map = np.log(a.clip(.01))
    donor_map = aligned_log(b, gauge) if gauge is not None else base_map
    hp = from_map(edge_strength(base_map), x, y, shape)
    hq = from_map(edge_strength(donor_map), x, y, shape)
    depth_profile = (np.log(p) - np.median(base_map[positive(a)])).clip(-3, 3)
    features = np.c_[np.ones(len(p)), np.abs(diff) * 3, depth_profile, (hp - hq) * 8, (hp + hq) * 4]
    return diff.astype(np.float32), features.astype(np.float32)


def quality(gt, p, dx):
    e = np.log(p) - np.log(gt) + dx
    centre = np.median(e)
    raw = np.abs(np.expm1(e)).mean()
    aligned = np.abs(np.expm1(e - centre)).mean()
    delta1 = (np.abs(e) < np.log(1.25)).mean()
    return float(raw), float(aligned), float(delta1), float(centre)


def extract_stage(stage, deadline, directory, rows):
    cache = directory / 'cache'
    cache.mkdir(exist_ok=True)
    cohort = data.V5Cohort()
    output = []
    for i, row in enumerate(rows):
        if i % 8 == 0:
            check(deadline)
        path = cache / f'{row.sample_id}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as obj:
                output.append({k: obj[k] for k in obj.files})
            continue
        rgb, camera, a, b, gt, pick, x, y, p, q, gt_input = input_records(row, cohort)
        record = dict(p=p, gt=gt, pick=pick, input_count=gt_input, zero=np.zeros_like(p))
        if stage == 'H01':
            for mode in ARM1[1:]:
                record[mode] = guided_patch(a, rgb, x, y, 4, mode).astype(np.float32)
        if stage == 'H02':
            h, w = rgb.shape[:2]
            fy, fx = np.meshgrid(np.linspace(.08 * h, .92 * h, 17),
                                 np.linspace(.08 * w, .92 * w, 23), indexing='ij')
            ax, ay = fx.ravel(), fy.ravel()
            ap, aq = from_map(a, ax, ay, rgb.shape[:2]), from_map(b, ax, ay, rgb.shape[:2])
            usable = positive(ap) & positive(aq)
            record['geomean'] = .5 * (np.log(q) - np.log(p))
            for mode in ('log', 'inverse'):
                diff, feat = donor_features(a, b, x, y, rgb.shape[:2], p, q, mode)
                ad, af = donor_features(a, b, ax[usable], ay[usable], rgb.shape[:2], ap[usable], aq[usable], mode)
                record[f'{mode}_diff'], record[f'{mode}_feat'] = diff, feat
                record[f'{mode}_anchor_diff'], record[f'{mode}_anchor_feat'] = ad, af
        if stage == 'H03':
            ch, cw = a.shape
            h, w = rgb.shape[:2]
            found = floor_plane(a, resize_camera(camera, (cw / w, ch / h)))
            if found is None:
                record['plane'] = np.array([0., 0., 0.], dtype=np.float32)
            else:
                record['plane'] = np.asarray(found, dtype=np.float32)
        if not all(np.isfinite(col).all() for col in record.values()):
            raise ArithmeticError(f'Nonfinite stage output in {stage} {row.sample_id}')
        tmp = path.with_suffix('.part')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, **record)
        tmp.replace(path)
        output.append(record)
        if (i + 1) % 24 == 0:
            print(f'{stage} {i+1}/{len(rows)}', flush=True)
    return output


def fit_gate(rows, records, indices, mode):
    """Fixed low-dimensional estimator of where to borrow donor shape."""
    groups = defaultdict(list)
    for i in indices:
        groups[rows[i].family].append(rows[i].group)
    rows_for_family = {k: len(set(v)) for k, v in groups.items()}
    feat, diff, targets, importance = [], [], [], []
    for i in indices:
        rec = records[i]
        group, fam = rows[i].group, rows[i].family
        ids = np.linspace(0, len(rec['gt']) - 1, 512).round().astype(int)
        y = np.log(rec['gt']) - np.log(rec['p'])
        feat.append(rec[f'{mode}_feat'][ids])
        diff.append(rec[f'{mode}_diff'][ids])
        targets.append(y[ids] - np.median(y))
        importance.append(np.full(len(ids), 1 / (groups[fam].count(group) * rows_for_family[fam])))
    features, shifts, y, weights = (np.concatenate(v).astype(np.float64)
                                   for v in (feat, diff, targets, importance))
    weights /= weights.sum()

    def function(coef):
        candidate = expit(np.einsum('ni,i->n', features, coef))
        err = .65 * candidate * shifts - y
        value = (weights * err ** 2).sum() + 0.0005 * (coef @ coef)
        derivative = 1.3 * weights * err * shifts * candidate * (1 - candidate)
        grad = np.einsum('n,ni->i', derivative, features) + .001 * coef
        return value, grad

    fit = minimize(function, np.zeros(features.shape[-1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': 50})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ArithmeticError(f'Gate failed: {fit.message}')
    return fit.x


def center_blend(rec, mode, coefficients=None):
    delta = rec[f'{mode}_diff']
    anchor = rec[f'{mode}_anchor_diff']
    if coefficients is None:
        return .33 * (delta - np.median(anchor))
    gate = .65 * expit(np.einsum('ni,i->n', rec[f'{mode}_feat'], coefficients))
    ref_gate = .65 * expit(np.einsum('ni,i->n', rec[f'{mode}_anchor_feat'], coefficients))
    return (delta * gate) - np.median(anchor * ref_gate)


def evaluation(stage, rows, records, directory):
    fields = ('split', 'arm', 'id', 'family', 'domain', 'group', 'n', 'input_count',
              'raw_absrel', 'aligned_absrel', 'delta1', 'log_bias', 'height', 'plane_support')
    params = {}
    with (directory / 'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split, train, test in data.real_folds(rows):
            if stage == 'H02':
                params[split] = {mode: fit_gate(rows, records, train, mode).tolist()
                                 for mode in ('log', 'inverse')}
            for i in test:
                row, rec = rows[i], records[i]
                estimate, support, _ = rec.get('plane', (0., 0., 0.))
                if stage == 'H01':
                    methods = {'baseline': rec['zero'], **{arm: rec[arm] for arm in ARM1[1:]}}
                elif stage == 'H02':
                    methods = {'baseline': rec['zero'], 'geomean': rec['geomean']}
                    for mode in ('log', 'inverse'):
                        methods[f'{mode}_shape'] = center_blend(rec, mode)
                        methods[f'{mode}_adaptive'] = center_blend(rec, mode, params[split][mode])
                else:
                    change = float(np.clip(np.log(1.55 / estimate), -.5, .5)) if estimate > 0 else 0.
                    methods = {'baseline': rec['zero'], 'fixed_20pct_up': np.log(1.2),
                               'height_abstain': .35 * change, 'height_full': change}
                for arm, dx in methods.items():
                    raw, aligned, delta, bias = quality(rec['gt'], rec['p'], dx)
                    writer.writerow(dict(split=split, arm=arm, id=row.sample_id, family=row.family, domain=row.domain,
                                         group=row.group, n=len(rec['gt']), input_count=int(rec['input_count']),
                                         raw_absrel=raw, aligned_absrel=aligned, delta1=delta, log_bias=bias,
                                         height=float(estimate), plane_support=float(support)))
            stream.flush()
    save(directory / 'gate.json', params)


def append_event(event):
    with (HERE / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(event, allow_nan=False) + '\n')


def main(argc: int, *argv: str) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', nargs='*', choices=STAGES, default=list(STAGES))
    cli.add_argument('--seconds', type=int, default=720)
    cfg = cli.parse_args(argv[1:])
    if not SANITY:
        raise RuntimeError('Activate the repository shared Python environment before running')
    cv2.setNumThreads(1)
    now = time.monotonic()
    deadline = now + cfg.seconds
    rows = data.index()
    source = source_digest()
    save(RUNS / 'input_manifest.json', [asdict(r) for r in rows])
    for stage in cfg.stage:
        start = time.monotonic()
        check(deadline)
        directory = RUNS / f'{stage}-{source}'
        directory.mkdir(parents=True, exist_ok=True)
        manifest = directory / 'done.json'
        if manifest.is_file() and (directory / 'per_frame.csv').is_file():
            print(f'{stage} already complete', flush=True)
            continue
        print(f'{stage} started', flush=True)
        append_event(dict(stage=stage, status='started', source=source, epoch_s=time.time()))
        try:
            records = extract_stage(stage, deadline, directory, rows)
            evaluation(stage, rows, records, directory)
        except Exception as err:
            append_event(dict(stage=stage, status='failed', source=source, message=str(err), epoch_s=time.time()))
            raise
        event = dict(stage=stage, status='completed', source=source, wall_s=time.monotonic() - start,
                     max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     frames=len(rows), downloads_bytes=0, epoch_s=time.time(), device='cpu',
                     command=list(argv), baseline_sha=data.BASE_SHA)
        save(manifest, event)
        append_event(event)
        print(f'{stage} completed in {event["wall_s"]:.2f}s', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
